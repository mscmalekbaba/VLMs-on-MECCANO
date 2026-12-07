#!/usr/bin/env python3
"""Strategy 2: LoRA fine-tuning of Qwen2.5-VL on a small, class-balanced subset of MECCANO train clips.

Same frames, prompt and answer format as zero_shot_eval.py: the model sees N frames plus the fixed
list of classes and learns to answer with the class name. Only LoRA adapters on the language model
are trained (vision encoder and all base weights stay frozen), and the loss is on the answer tokens only.

After every epoch the adapter is scored on a class-balanced subset of val with the zero-shot protocol
(generate, then map the answer to a class). The best adapter by val mean per-class accuracy is kept in
<out_dir>/best_adapter. Test is evaluated once at the end, with the zero-shot script:
    python zero_shot_eval.py --data_dir ... --split test --num_frames 16 --max_pixels 200704 \
        --adapter <out_dir>/best_adapter --out_dir <out_dir>/test

The training subset uses the same selection as extract_features.py (--per_class, --seed), so the
linear probe and LoRA can be trained on exactly the same clips.

An interrupted run (for example a Colab disconnect) resumes with the same command: a checkpoint is
written every --save_every optimizer steps and at the end of every epoch. Put --out_dir on Drive.

Keep this file in one folder with zero_shot_eval.py and extract_features.py.

Quick test first (a few steps, then one val pass on a few clips):
    python lora_train.py --data_dir /content/meccano --out_dir /content/lora_test --max_steps 3 --val_per_class 1
"""
import argparse
import inspect
import json
import math
import os
import random
import shutil
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

from extract_features import clip_key, select_rows
from zero_shot_eval import (
    add_fp16_overflow_guard,
    ask,
    build_class_names,
    build_prompt,
    compute_metrics,
    load_model,
    match_class,
    pretty,
    read_split,
    sample_frame_paths,
)

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SCALER_GROWTH_INTERVAL = 50  # fp16 loss scale may grow again after 50 good steps (default 2000 > whole run)


# ----------------------------------------------------------------------------- data
def jittered_frame_paths(data_dir, split, row, num_frames, rng):
    """One random frame from each of num_frames equal segments (training-time augmentation)."""
    s, e = row["start"], row["end"]
    edges = np.linspace(s, e + 1, num_frames + 1)
    idx = [min(e, int(rng.uniform(edges[k], edges[k + 1]))) for k in range(num_frames)]
    folder = os.path.join(data_dir, split, row["video"])
    return [os.path.join(folder, f"{i:05d}.jpg") for i in idx]


def build_example(processor, frame_paths, prompt, answer, max_pixels):
    """Chat with the user turn (video + prompt) and the assistant answer, tokenised.
    Returns (inputs, a, e): the answer tokens are input_ids[a .. e], e being <|im_end|>."""
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": ["file://" + p for p in frame_paths], "max_pixels": max_pixels},
                {"type": "text", "text": prompt},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    fixed = dict(video_kwargs)
    if isinstance(fixed.get("fps"), (list, tuple)):  # same fix as zero_shot_eval.ask
        fixed["fps"] = fixed["fps"][0]
    last_err = None
    for kw in (fixed, {}):
        try:
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt", **kw
            )
            break
        except Exception as err:
            last_err = err
    else:
        raise last_err

    tok = processor.tokenizer
    ids = inputs["input_ids"][0]
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    header = len(tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"])
    a = int((ids == im_start).nonzero()[-1]) + header
    e = int((ids == im_end).nonzero()[-1])
    if not a < e:
        raise RuntimeError(f"could not locate the answer tokens (a={a}, e={e})")
    return inputs, a, e


class ClipDataset(torch.utils.data.Dataset):
    """Builds one tokenised training example per clip (runs in DataLoader workers)."""

    def __init__(self, rows, names, args, processor, prompt):
        self.rows, self.names, self.args, self.processor, self.prompt = rows, names, args, processor, prompt
        self.epoch = 0  # set before each epoch; workers are re-created per epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r, a = self.rows[i], self.args
        if a.no_jitter:
            paths = sample_frame_paths(a.data_dir, "train", r, a.num_frames)
        else:
            rng = random.Random(f"{a.seed}-{self.epoch}-{i}")  # same frames again after a resume
            paths = jittered_frame_paths(a.data_dir, "train", r, a.num_frames, rng)
        try:
            inputs, s, e = build_example(self.processor, paths, self.prompt, pretty(self.names[r["label"]]),
                                         a.max_pixels)
        except Exception as err:
            print(f"  skipping {clip_key(r)}: {type(err).__name__}: {err}", flush=True)
            return None
        return dict(inputs=inputs, a=s, e=e, key=clip_key(r))


def keep_item(x):  # DataLoader collate for batch_size=None (module level, so workers can pickle it)
    return x


# ----------------------------------------------------------------------------- model
def lm_lora_targets(model):
    """Full names of the language-model linear layers to adapt (vision encoder excluded)."""
    out = []
    for n, m in model.named_modules():
        parts = n.split(".")
        if isinstance(m, torch.nn.Linear) and parts[-1] in PROJ and "visual" not in parts and "layers" in parts:
            out.append(n)
    if not out:
        raise RuntimeError("no language-model projection layers found for LoRA")
    return out


def logits_keep_kw(model):
    params = inspect.signature(model.get_base_model().forward).parameters
    for k in ("logits_to_keep", "num_logits_to_keep"):
        if k in params:
            return k
    return None


def answer_loss(model, batch, a, e, keep_kw):
    """Mean cross-entropy over the answer tokens (positions a..e); only the needed logits are computed."""
    ids = batch["input_ids"]
    T = ids.shape[1]
    kw = {keep_kw: T - a + 1} if keep_kw else {}
    logits = model(**batch, use_cache=False, **kw).logits[0]
    off = T - logits.shape[0]  # 0 if the full sequence of logits came back
    pred = logits[a - 1 - off: e - off]  # position t predicts token t + 1
    return F.cross_entropy(pred.float(), ids[0, a: e + 1])


# ----------------------------------------------------------------------------- checkpoints
def save_adapter(model, path):
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)


def save_checkpoint(path, model, opt, sched, scaler, state):
    trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    blob = dict(trainable=trainable, opt=opt.state_dict(), sched=sched.state_dict(),
                scaler=scaler.state_dict(), state=state)
    torch.save(blob, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(path, model, opt, sched, scaler):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(blob["trainable"], strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if unexpected or trainable - set(blob["trainable"]):
        raise SystemExit(f"{path} does not match this LoRA setup. Use a new --out_dir.")
    opt.load_state_dict(blob["opt"])
    sched.load_state_dict(blob["sched"])
    sc = blob["scaler"]
    if scaler.is_enabled() and sc:
        if sc["scale"] < 1:  # halved over and over by NaN steps: gradients would underflow to zero
            print(f"  loss scale had collapsed to {sc['scale']:.1e}; resetting it to 1024")
            sc["scale"], sc["_growth_tracker"] = 1024.0, 0
        sc["growth_interval"] = SCALER_GROWTH_INTERVAL
    scaler.load_state_dict(sc)
    state = blob["state"]
    state.setdefault("nonfinite", 0)
    return state


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="folder with train.csv, val.csv and train/, val/ frames")
    ap.add_argument("--out_dir", required=True, help="put this on Drive so it survives a disconnect")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--num_frames", type=int, default=16, help="even number; 16 matches the zero-shot table")
    ap.add_argument("--max_pixels", type=int, default=224 * 224 * 4, help="per frame; 200704 matches zero-shot")
    ap.add_argument("--per_class", type=int, default=10, help="train clips per class (class-balanced few-shot)")
    ap.add_argument("--val_per_class", type=int, default=5, help="val clips per class for model selection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_accum", type=int, default=8, help="clips per optimizer step (batch size is 1)")
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps with linear warm-up")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--no_jitter", action="store_true", help="always the same evenly spaced frames per clip")
    ap.add_argument("--load_4bit", action="store_true", help="QLoRA: 4-bit base model (needs bitsandbytes)")
    ap.add_argument("--classes_json", default=None)
    ap.add_argument("--save_every", type=int, default=20, help="checkpoint every N optimizer steps")
    ap.add_argument("--num_workers", type=int, default=2, help="processes that load and tokenise frames")
    ap.add_argument("--eval_zero_shot", action="store_true",
                    help="score the untrained model on the same val subset first, as a reference")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (quick test)")
    args = ap.parse_args()

    # ---- data
    rows_tr = read_split(args.data_dir, "train")
    rows_va = read_split(args.data_dir, "val")
    names = build_class_names(args.data_dir, rows_tr, args.classes_json)
    train = select_rows(rows_tr, args.per_class, args.seed, 0)
    val = select_rows(rows_va, args.val_per_class, args.seed, 0)
    print(f"train: {len(train)} of {len(rows_tr)} clips ({100 * len(train) / max(len(rows_tr), 1):.1f}%), "
          f"{len({r['label'] for r in train})} classes | val subset: {len(val)} of {len(rows_va)} clips | "
          f"{len(names)} classes in the label map")
    prompt = build_prompt(names)

    # ---- output folder (resume only with identical settings)
    os.makedirs(args.out_dir, exist_ok=True)
    skip = {"out_dir", "save_every", "num_workers", "max_steps", "eval_zero_shot"}
    run_cfg = {k: v for k, v in vars(args).items() if k not in skip}
    run_cfg["data_dir"] = os.path.abspath(args.data_dir)
    cfg_path = os.path.join(args.out_dir, "run_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        if old != run_cfg:
            diff = {k: (old.get(k), run_cfg.get(k)) for k in set(old) | set(run_cfg) if old.get(k) != run_cfg.get(k)}
            raise SystemExit(f"{args.out_dir} was created with different settings (old, new): {diff}\n"
                             "Use a new --out_dir, or delete this folder.")
    with open(cfg_path, "w") as f:
        json.dump(run_cfg, f, indent=2)
    with open(os.path.join(args.out_dir, "train_clips.jsonl"), "w") as f:
        for r in train:
            f.write(json.dumps(dict(key=clip_key(r), label=r["label"])) + "\n")
    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    best_dir = os.path.join(args.out_dir, "best_adapter")
    pred_dir = os.path.join(args.out_dir, "val_predictions")
    os.makedirs(pred_dir, exist_ok=True)

    first = sample_frame_paths(args.data_dir, "train", train[0], args.num_frames)[0]
    if not os.path.exists(first):
        raise SystemExit(f"Frame not found: {first}. Check --data_dir and the frame layout.")

    # ---- model + LoRA
    from peft import LoraConfig, get_peft_model

    model, processor = load_model(args.model, args.load_4bit, fp16_guard=False)  # guard added after LoRA
    cuda = torch.cuda.is_available()
    base_dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
    targets = lm_lora_targets(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(args.seed)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                             lora_dropout=args.lora_dropout, target_modules=targets, bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # adapters in fp32 even when the base is fp16/bf16
        p.data = p.data.float()
    n_train = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA on {len(targets)} language-model layers: {n_train / 1e6:.1f}M trainable of {n_all / 1e6:.0f}M "
          f"({100 * n_train / n_all:.2f}%), base dtype {base_dtype}")
    if base_dtype == torch.float16:
        print(f"fp16: overflow guard on {add_fp16_overflow_guard(model)} hooks (changes nothing unless a value overflows)")
    keep_kw = logits_keep_kw(model)
    device = model.device

    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warm = max(1, int(args.warmup * total_steps))

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    # fp16 (T4) needs loss scaling against underflow; bf16 and fp32 do not
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cuda and base_dtype == torch.float16),
                                  growth_interval=SCALER_GROWTH_INTERVAL)

    state = dict(epoch=0, pos=0, step=0, best=None, val_pending=False, history=[], skipped=0, nonfinite=0,
                 train_time=0.0)
    if os.path.exists(ckpt_path):
        state = load_checkpoint(ckpt_path, model, opt, sched, scaler)
        print(f"Resuming: epoch {state['epoch'] + 1}, clip {state['pos']} of {len(train)}, "
              f"optimizer step {state['step']} of {total_steps}")

    # ---- sanity check: the loss really sits on the answer tokens
    inputs, a, e = build_example(processor, sample_frame_paths(args.data_dir, "train", train[0], args.num_frames),
                                 prompt, pretty(names[train[0]["label"]]), args.max_pixels)
    target = processor.tokenizer.decode(inputs["input_ids"][0, a:e + 1])
    print(f"Example: {inputs['input_ids'].shape[1]} tokens; loss on {e - a + 1} of them: {target!r}")
    if pretty(names[train[0]["label"]]) not in target:
        raise SystemExit("The answer tokens do not match the class name; the chat template may have changed.")

    # ---- helpers
    def log(rec):
        with open(os.path.join(args.out_dir, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def run_val(tag):
        model.eval()
        preds, t0 = [], time.time()
        for i, r in enumerate(val):
            paths = sample_frame_paths(args.data_dir, "val", r, args.num_frames)
            try:
                ans = ask(model, processor, paths, prompt, args.max_pixels)
            except Exception as err:
                ans = f"[ERROR] {type(err).__name__}: {err}"
            pred, how = match_class(ans, names)
            preds.append(dict(key=clip_key(r), label=r["label"], pred=pred, match=how, answer=ans))
            if (i + 1) % 50 == 0:
                print(f"  val {i + 1}/{len(val)} ({(time.time() - t0) / (i + 1):.1f} s/clip)", flush=True)
        model.train()
        with open(os.path.join(pred_dir, f"{tag}.jsonl"), "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        m = compute_metrics(preds, names)
        m.pop("per_class")
        m.pop("majority_class_baseline_top1")
        m.pop("majority_class")
        m["tag"] = tag
        m["step"] = state["step"]
        print(f"VAL {tag}: top1 {m['top1']:.2f}  mean per-class {m['mean_per_class']:.2f}  "
              f"unparsed {m['unparsed_answers']}  most common: {list(m['most_common_predictions'].items())[:3]}",
              flush=True)
        return m

    def finish_epoch_val():
        tag = f"epoch{state['epoch']}"
        m = run_val(tag)
        state["history"].append(m)
        if state["best"] is None or m["mean_per_class"] > state["best"]["mean_per_class"]:
            state["best"] = m
            save_adapter(model, best_dir)
            print(f"  new best -> {best_dir}")
        state["val_pending"] = False
        save_checkpoint(ckpt_path, model, opt, sched, scaler, state)

    # ---- optional reference: the untrained model on the same val subset (LoRA starts as a no-op)
    if args.eval_zero_shot and state["step"] == 0 and state["pos"] == 0 and not state["history"]:
        state["history"].append(run_val("zero_shot"))
        save_checkpoint(ckpt_path, model, opt, sched, scaler, state)

    if state["val_pending"]:  # interrupted during the end-of-epoch validation
        finish_epoch_val()

    # ---- training
    ds = ClipDataset(train, names, args, processor, prompt)
    model.train()
    t_start, peak = time.time(), 0.0
    window_loss, window_ok, ooms, bad_run = [], 0, 0, 0
    stop = False
    while state["epoch"] < args.epochs and not stop:
        epoch = state["epoch"]
        order = list(range(len(train)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        ds.epoch = epoch
        loader = torch.utils.data.DataLoader(ds, batch_size=None, sampler=order[state["pos"]:],
                                             num_workers=args.num_workers, collate_fn=keep_item)
        opt.zero_grad(set_to_none=True)
        window_loss, window_ok = [], 0
        t_win = time.time()
        for item in loader:
            state["pos"] += 1
            pos = state["pos"]
            win_start = (pos - 1) // args.grad_accum * args.grad_accum
            win_size = min(args.grad_accum, len(train) - win_start)
            if item is None:
                state["skipped"] += 1
            else:
                batch = None
                try:
                    batch = item["inputs"].to(device)
                    loss = answer_loss(model, batch, item["a"], item["e"], keep_kw)
                    ooms = 0
                    if torch.isfinite(loss):
                        scaler.scale(loss / win_size).backward()
                        window_loss.append(loss.item())
                        window_ok += 1
                        bad_run = 0
                    else:  # skip this clip only; the other clips of the step still count
                        state["nonfinite"] += 1
                        bad_run += 1
                        with open(os.path.join(args.out_dir, "nonfinite_clips.jsonl"), "a") as f:
                            f.write(json.dumps(dict(key=item["key"], epoch=epoch + 1, step=state["step"] + 1,
                                                    loss=str(loss.item()))) + "\n")
                        print(f"  non-finite loss on {item['key']}; clip skipped "
                              f"({state['nonfinite']} so far)", flush=True)
                        if bad_run >= 2 * args.grad_accum:
                            raise SystemExit(
                                f"Stopping: {bad_run} clips in a row gave a non-finite loss, so the model itself "
                                "overflows now, not a few odd clips. The last checkpoint is intact. Options: a bf16 "
                                "GPU (L4/A100, same command resumes), or a new --out_dir with a lower --lr.")
                except torch.cuda.OutOfMemoryError:
                    ooms += 1
                    state["skipped"] += 1
                    del batch
                    torch.cuda.empty_cache()
                    print(f"  out of GPU memory on a clip of {item['inputs']['input_ids'].shape[1]} tokens; skipped",
                          flush=True)
                    if ooms >= 3:
                        raise SystemExit("Out of memory 3 times in a row: lower --max_pixels or --num_frames, "
                                         "or use --load_4bit (then rerun zero-shot with the same settings).")
            if pos % args.grad_accum and pos != len(train):
                continue
            # ---- optimizer step
            gnorm, skipped_step = float("nan"), True
            if window_ok:
                scale_before = scaler.get_scale()
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                scaler.step(opt)  # skips the update by itself if a gradient overflowed (fp16)
                scaler.update()
                skipped_step = scaler.is_enabled() and scaler.get_scale() < scale_before
            opt.zero_grad(set_to_none=True)
            sched.step()
            state["step"] += 1
            dt = time.time() - t_win
            state["train_time"] += dt
            if cuda:
                peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
            rec = dict(step=state["step"], epoch=epoch + 1, pos=pos,
                       loss=float(np.mean(window_loss)) if window_loss else None,
                       lr=sched.get_last_lr()[0], grad_norm=gnorm, sec_per_clip=dt / max(1, pos - win_start),
                       peak_gpu_gb=round(peak, 2), clips_used=window_ok, update_skipped=bool(skipped_step),
                       loss_scale=scaler.get_scale() if scaler.is_enabled() else None,
                       nonfinite_total=state["nonfinite"])
            log(rec)
            if state["step"] % 5 == 0 or state["step"] <= 3:
                left = (total_steps - state["step"]) * args.grad_accum * rec["sec_per_clip"] / 60
                loss_txt = f"{rec['loss']:.4f}" if rec["loss"] is not None else "n/a"
                note = "  (update skipped: fp16 gradient overflow, loss scale lowered)" if skipped_step and window_ok else ""
                print(f"[epoch {epoch + 1}/{args.epochs} step {state['step']}/{total_steps}] loss {loss_txt} "
                      f"lr {rec['lr']:.2e} |g| {gnorm:.2f}  {rec['sec_per_clip']:.1f} s/clip  "
                      f"peak {peak:.1f} GB  ~{left:.0f} min of training left{note}", flush=True)
            window_loss, window_ok = [], 0
            t_win = time.time()
            if state["step"] % args.save_every == 0:
                save_checkpoint(ckpt_path, model, opt, sched, scaler, state)
            if args.max_steps and state["step"] >= args.max_steps:
                stop = True
                break
        if not stop:  # epoch finished: checkpoint first, then validate
            state["epoch"] += 1
            state["pos"] = 0
            state["val_pending"] = True
            save_checkpoint(ckpt_path, model, opt, sched, scaler, state)
            finish_epoch_val()

    if stop:
        save_checkpoint(ckpt_path, model, opt, sched, scaler, state)
        print(f"Stopped after {state['step']} steps (--max_steps). Checking val and saving the adapter.")
        m = run_val(f"step{state['step']}")
        save_adapter(model, os.path.join(args.out_dir, "test_adapter"))
        print(f"Quick test done: val top1 {m['top1']:.2f}. Remove --max_steps (and use a new --out_dir) "
              "for the real run.")
        return

    save_adapter(model, os.path.join(args.out_dir, "final_adapter"))
    best = state["best"]
    summary = dict(model=args.model + (" (4-bit)" if args.load_4bit else ""), train_clips=len(train),
                   train_fraction=len(train) / max(len(rows_tr), 1), val_clips=len(val),
                   trainable_params_m=round(n_train / 1e6, 2), optimizer_steps=state["step"],
                   skipped_clips=state["skipped"], nonfinite_clips=state["nonfinite"], train_time_min=round(state["train_time"] / 60, 1),
                   peak_gpu_mem_gb=round(peak, 2) if cuda else None,
                   best=best, history=state["history"])
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. Best on val: {best['tag']} (mean per-class {best['mean_per_class']:.2f}, top1 {best['top1']:.2f}).")
    print("Evaluate on test once with:\n"
          f"  python zero_shot_eval.py --data_dir {args.data_dir} --split test --num_frames {args.num_frames} "
          f"--max_pixels {args.max_pixels}{' --load_4bit' if args.load_4bit else ''} "
          f"--adapter {best_dir} --out_dir {os.path.join(args.out_dir, 'test')}")


if __name__ == "__main__":
    main()
