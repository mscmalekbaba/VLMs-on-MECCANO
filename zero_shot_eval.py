#!/usr/bin/env python3
"""Zero-shot action recognition on MECCANO with Qwen2.5-VL.

Reads the same split files and frame layout as the thesis code:
    <data_dir>/{train,val,test}.csv      header + rows: video_id,action_id,action_name,frame_start,frame_end
    <data_dir>/<split>/<video_id:04d>/<frame:05d>.jpg

For each clip it samples N frames, shows them to the VLM as a video, asks for one action name
from the fixed list of classes, maps the answer back to a class, and reports Top-1 accuracy and
mean per-class accuracy. Predictions are appended to a .jsonl file, so an interrupted run
(for example a Colab disconnect) can be resumed with the same command.

Not yet tested on a GPU: check the first few raw answers in predictions.jsonl before a full run.
"""
import argparse
import csv
import difflib
import json
import os
import random
import re
import time
from collections import defaultdict

import numpy as np


# ----------------------------------------------------------------------------- data
def read_split(data_dir, split):
    path = os.path.join(data_dir, f"{split}.csv")
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for r in reader:
            if len(r) != 5:
                continue
            vid, label, name, start, end = [x.strip() for x in r]
            rows.append(
                dict(
                    video=vid.zfill(4),
                    label=int(label),
                    name=name,
                    start=int(re.sub(r"\D", "", start)),  # "03450.jpg" -> 3450
                    end=int(re.sub(r"\D", "", end)),
                )
            )
    return rows


def build_class_names(data_dir, rows, classes_json=None):
    """label id -> readable class name (from the csv, or from a json {id: name} file)."""
    if classes_json:
        with open(classes_json) as f:
            return {int(k): v for k, v in json.load(f).items()}
    names = {}
    for split in ("train", "val", "test"):
        p = os.path.join(data_dir, f"{split}.csv")
        if os.path.exists(p):
            for r in read_split(data_dir, split):
                names.setdefault(r["label"], r["name"])
    for r in rows:
        names.setdefault(r["label"], r["name"])
    return names


def pretty(name):
    return name.replace("_", " ").strip()


def sample_frame_paths(data_dir, split, row, num_frames):
    idx = np.linspace(row["start"], row["end"], num_frames).round().astype(int)
    folder = os.path.join(data_dir, split, row["video"])
    return [os.path.join(folder, f"{i:05d}.jpg") for i in idx]


# ----------------------------------------------------------------------------- answer parsing
def norm(s):
    s = s.lower().replace("_", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_class(answer, names):
    """Map free text to a class id. Returns (label or None, how)."""
    lookup = {norm(n): k for k, n in names.items()}
    t = norm(answer)
    if t in lookup:
        return lookup[t], "exact"
    inside = [n for n in lookup if n and n in t]
    if inside:
        return lookup[max(inside, key=len)], "contained"
    close = difflib.get_close_matches(t, list(lookup), n=1, cutoff=0.6)
    if close:
        return lookup[close[0]], "fuzzy"
    return None, "none"


def build_prompt(names):
    options = "\n".join(f"- {pretty(names[k])}" for k in sorted(names))
    return (
        "This video shows a person assembling a toy model from an egocentric (head-mounted) camera.\n"
        "Which action is being performed? Choose exactly one from this list:\n"
        f"{options}\n"
        "Answer with the action name only."
    )


# ----------------------------------------------------------------------------- model
def add_fp16_overflow_guard(model):
    """fp16 (T4) can overflow past 65504 to inf in the language model, and the next RMSNorm turns that
    into NaN. These hooks replace +-inf by +-65504 at the places where it would spread: inputs of the
    norms and of the MLP down-projection, outputs of o_proj / down_proj and of every decoder layer.
    Finite values are never changed (they are all within +-65504), so a clip that did not overflow gives
    exactly the same result as without the guard. Call it after LoRA wrapping or merging. No-op for bf16."""
    import torch

    M = torch.finfo(torch.float16).max

    def fix(t):
        return t.clamp(-M, M) if torch.is_tensor(t) and t.dtype == torch.float16 else t

    def pre(mod, args):
        return (fix(args[0]),) + tuple(args[1:]) if args else None

    def post(mod, inp, out):
        return (fix(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else fix(out)

    n = 0
    for name, m in model.named_modules():
        parts = name.split(".")
        if "visual" in parts or not parts[-1]:
            continue
        last = parts[-1]
        if last in ("input_layernorm", "post_attention_layernorm", "norm") or last == "down_proj":
            m.register_forward_pre_hook(pre)
            n += 1
        if last in ("o_proj", "down_proj") or (len(parts) > 1 and parts[-2] == "layers" and last.isdigit()):
            m.register_forward_hook(post)
            n += 1
    return n


def load_model(model_id, load_4bit, adapter=None, fp16_guard=True):
    """Load Qwen2.5-VL. With `adapter` (a folder saved by lora_train.py), the LoRA weights are added;
    without 4-bit they are merged into the base weights, so latency is the same as the base model."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if torch.cuda.is_available():
        major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if major >= 8 else torch.float16  # T4 has no bf16
        kwargs = dict(torch_dtype=dtype, attn_implementation="sdpa", device_map="auto")
    else:  # CPU: only for testing the pipeline with a tiny model
        dtype = torch.float32
        kwargs = dict(torch_dtype=dtype, attn_implementation="sdpa")
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4"
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).eval()
        if not load_4bit:
            model = model.merge_and_unload().eval()
    if fp16_guard and dtype == torch.float16:
        add_fp16_overflow_guard(model)
    return model, processor


def ask(model, processor, frame_paths, prompt, max_pixels, max_new_tokens=24):
    import torch
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": ["file://" + p for p in frame_paths], "max_pixels": max_pixels},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    # Newer transformers expect a single number for fps, while qwen-vl-utils returns a list.
    fixed = dict(video_kwargs)
    if isinstance(fixed.get("fps"), (list, tuple)):
        fixed["fps"] = fixed["fps"][0]
    last_err = None
    for kw in (fixed, {}):  # second attempt: let the processor use its defaults
        try:
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt", **kw
            ).to(model.device)
            break
        except Exception as e:
            last_err = e
    else:
        raise last_err
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out = out[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


# ----------------------------------------------------------------------------- metrics
def compute_metrics(preds, names):
    n = len(preds)
    correct = sum(p["pred"] == p["label"] for p in preds)
    per = defaultdict(lambda: [0, 0])  # label -> [correct, total]
    for p in preds:
        per[p["label"]][1] += 1
        per[p["label"]][0] += int(p["pred"] == p["label"])
    per_class = {k: v[0] / v[1] for k, v in per.items()}
    label_counts = defaultdict(int)
    answer_counts = defaultdict(int)
    for p in preds:
        label_counts[p["label"]] += 1
        answer_counts[names.get(p["pred"], "UNPARSED")] += 1
    top_label, top_n = max(label_counts.items(), key=lambda kv: kv[1]) if label_counts else (None, 0)
    return {
        "majority_class_baseline_top1": 100 * top_n / n if n else 0.0,
        "majority_class": names.get(top_label),
        "random_baseline_top1": 100 / max(len(names), 1),
        "most_common_predictions": dict(sorted(answer_counts.items(), key=lambda kv: -kv[1])[:10]),
        "num_clips": n,
        "top1": 100 * correct / n if n else 0.0,
        "mean_per_class": 100 * float(np.mean(list(per_class.values()))) if per_class else 0.0,
        "num_classes_in_split": len(per_class),
        "unparsed_answers": sum(p["pred"] is None for p in preds),
        "per_class": {names.get(k, str(k)): 100 * v for k, v in sorted(per_class.items())},
    }


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="folder with <split>.csv and <split>/<video>/<frame>.jpg")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--num_frames", type=int, default=8, help="even number (Qwen merges frame pairs)")
    ap.add_argument("--max_pixels", type=int, default=224 * 224 * 2, help="per-frame pixel cap; lower it if out of memory")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (0 = all); use for a quick test")
    ap.add_argument("--shuffle_seed", type=int, default=0, help="with --limit: random subset instead of the first N (-1 = first N)")
    ap.add_argument("--load_4bit", action="store_true", help="4-bit quantization (needs bitsandbytes)")
    ap.add_argument("--classes_json", default=None, help="optional {id: name} json if the csv has no class names")
    ap.add_argument("--out_dir", default="results/zero_shot")
    ap.add_argument("--dry_run", action="store_true", help="no model: random answers, to test the pipeline")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder from lora_train.py (e.g. .../best_adapter)")
    args = ap.parse_args()

    rows = read_split(args.data_dir, args.split)
    names = build_class_names(args.data_dir, rows, args.classes_json)
    print(f"{len(rows)} clips, {len(names)} classes. Example class names: "
          f"{[names[k] for k in sorted(names)[:5]]}")
    if args.limit:
        if args.shuffle_seed >= 0:
            random.Random(args.shuffle_seed).shuffle(rows)
        rows = rows[: args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    # Refuse to resume a folder that was produced with different settings.
    run_cfg = dict(model=args.model, split=args.split, num_frames=args.num_frames,
                   max_pixels=args.max_pixels, load_4bit=args.load_4bit)
    if args.adapter:  # only added when set, so existing zero-shot folders still resume
        run_cfg["adapter"] = os.path.abspath(args.adapter)
    cfg_path = os.path.join(args.out_dir, "run_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old_cfg = json.load(f)
        if old_cfg != run_cfg:
            raise SystemExit(
                f"{args.out_dir} was created with different settings:\n  old: {old_cfg}\n  new: {run_cfg}\n"
                "Use a new --out_dir (for example results/zs_16f_200k), or delete this folder."
            )
    elif os.path.exists(os.path.join(args.out_dir, "predictions.jsonl")):
        raise SystemExit(
            f"{args.out_dir} has results from an older version of the script (no run_config.json), "
            "so I can't tell which settings produced them. Use a new --out_dir or delete the folder."
        )
    with open(cfg_path, "w") as f:
        json.dump(run_cfg, f, indent=2)
    pred_path = os.path.join(args.out_dir, "predictions.jsonl")
    done = {}
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for line in f:
                d = json.loads(line)
                if str(d.get("answer", "")).startswith("[ERROR]"):
                    continue  # retry clips that failed before
                done[d["key"]] = d
        print(f"Resuming: {len(done)} clips already done.")

    prompt = build_prompt(names)
    model = processor = None
    if not args.dry_run:
        first = sample_frame_paths(args.data_dir, args.split, rows[0], args.num_frames)[0]
        if not os.path.exists(first):
            raise SystemExit(f"Frame not found: {first}. Check --data_dir and the frame layout.")
        model, processor = load_model(args.model, args.load_4bit, args.adapter)

    rng = random.Random(0)
    consecutive_errors = 0
    with open(pred_path, "a") as fout:
        for i, row in enumerate(rows):
            key = f"{row['video']}_{row['start']}_{row['end']}_{row['label']}"
            if key in done:
                continue
            t0 = time.time()
            if args.dry_run:
                answer = pretty(names[rng.choice(sorted(names))])
            else:
                paths = sample_frame_paths(args.data_dir, args.split, row, args.num_frames)
                try:
                    answer = ask(model, processor, paths, prompt, args.max_pixels)
                except Exception as e:  # keep going; the error is recorded
                    answer = f"[ERROR] {type(e).__name__}: {e}"
            latency = time.time() - t0
            if answer.startswith("[ERROR]"):
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    raise SystemExit(f"Stopping: 3 clips in a row failed. Last error:\n{answer}")
            else:
                consecutive_errors = 0
            pred, how = match_class(answer, names)
            rec = dict(key=key, label=row["label"], pred=pred, match=how, answer=answer, latency_s=round(latency, 3))
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            done[key] = rec
            if (i + 1) % 25 == 0 or i < 3:
                print(f"[{i + 1}/{len(rows)}] gt={names[row['label']]!r} answer={answer!r} -> {how}")

    preds = [done[k] for k in done if k in {f"{r['video']}_{r['start']}_{r['end']}_{r['label']}" for r in rows}]
    metrics = compute_metrics(preds, names)
    metrics["model"] = args.model + (" (4-bit)" if args.load_4bit else "") + (" + LoRA" if args.adapter else "")
    if args.adapter:
        metrics["adapter"] = os.path.abspath(args.adapter)
    metrics["num_frames"] = args.num_frames
    metrics["max_pixels"] = args.max_pixels
    lat = [p["latency_s"] for p in preds]
    metrics["mean_latency_s"] = float(np.mean(lat)) if lat else None
    if not args.dry_run:
        import torch

    if not args.dry_run and torch.cuda.is_available():
        metrics["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out_dir, "per_class.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "accuracy_percent"])
        for k, v in metrics["per_class"].items():
            w.writerow([k, round(v, 2)])
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()