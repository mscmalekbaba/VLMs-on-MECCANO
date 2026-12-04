#!/usr/bin/env python3
"""Strategy 1, step 1: extract frozen Qwen2.5-VL features for MECCANO clips.

Nothing is trained here. Each clip is shown to the frozen VLM once (one forward pass, no text
generation) and two kinds of hidden states are saved from three layers of the language model:
    mean : average over the video-token positions (what the model "saw")
    last : state of the last prompt token (what the model "understood" after the question)
A linear classifier is trained on these features by probe.py.

Uses the same split files and frame layout as zero_shot_eval.py (keep both files in one folder).

Output folder:
    features.f32    raw float32 matrix, one row per clip, shape (clips, 2, layers, hidden)
    index.jsonl     one line per clip: key, label
    meta.json       layers and sizes
    run_config.json settings (a folder is only resumed with identical settings)

An interrupted run (for example a Colab disconnect) resumes with the same command.

Not yet tested on a GPU: run with --limit 20 first and check that it finishes and prints the shape.
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import numpy as np

from zero_shot_eval import build_class_names, read_split, sample_frame_paths

PROMPT = (
    "This video shows a person assembling a toy model from an egocentric (head-mounted) camera. "
    "What action is being performed?"
)


def select_rows(rows, per_class, seed, limit):
    """Class-balanced subset (at most per_class clips per class), then optional random limit."""
    rows = list(rows)
    if per_class:
        by = defaultdict(list)
        for r in rows:
            by[r["label"]].append(r)
        rng = random.Random(seed)
        picked = []
        for lab in sorted(by):
            group = by[lab][:]
            rng.shuffle(group)
            picked += group[:per_class]
        rows = picked
    if limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def clip_key(r):
    return f"{r['video']}_{r['start']}_{r['end']}_{r['label']}"


def load_model(model_id, load_4bit):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    major = torch.cuda.get_device_capability()[0]
    dtype = torch.bfloat16 if major >= 8 else torch.float16  # T4 has no bf16
    kwargs = dict(torch_dtype=dtype, attn_implementation="sdpa", device_map="auto")
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4"
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def num_llm_layers(model):
    cfg = model.config
    for obj in (cfg, getattr(cfg, "text_config", None)):
        n = getattr(obj, "num_hidden_layers", None) if obj is not None else None
        if n:
            return int(n)
    return 36  # Qwen2.5-VL-3B


def video_token_id(model, processor):
    tid = getattr(model.config, "video_token_id", None)
    if tid is None:
        tid = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    return tid


def embed(model, processor, frame_paths, max_pixels, layers, vid_tok):
    """Returns a float32 array (2, len(layers), hidden): [mean over video tokens, last token]."""
    import torch
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": ["file://" + p for p in frame_paths], "max_pixels": max_pixels},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    fixed = dict(video_kwargs)
    if isinstance(fixed.get("fps"), (list, tuple)):  # newer transformers want a single number
        fixed["fps"] = fixed["fps"][0]
    last_err = None
    for kw in (fixed, {}):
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
        out = model(**inputs, output_hidden_states=True, return_dict=True)
    hs = out.hidden_states  # tuple: embeddings + one entry per layer
    mask = inputs["input_ids"][0] == vid_tok
    if int(mask.sum()) == 0:
        raise RuntimeError("no video tokens found in the input (wrong video token id?)")
    mean_f = torch.stack([hs[l][0][mask].float().mean(0) for l in layers])
    last_f = torch.stack([hs[l][0, -1].float() for l in layers])
    return torch.stack([mean_f, last_f]).cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out_dir", required=True, help="one folder per split, e.g. feats/train")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--num_frames", type=int, default=8, help="even number")
    ap.add_argument("--max_pixels", type=int, default=224 * 224 * 2)
    ap.add_argument("--per_class", type=int, default=0, help="at most N clips per class (class-balanced); 0 = all")
    ap.add_argument("--limit", type=int, default=0, help="random subset of N clips for a quick test; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--classes_json", default=None)
    ap.add_argument("--dry_run", action="store_true", help="no model: random features, to test the pipeline")
    args = ap.parse_args()

    rows = read_split(args.data_dir, args.split)
    names = build_class_names(args.data_dir, rows, args.classes_json)
    rows = select_rows(rows, args.per_class, args.seed, args.limit)
    print(f"{args.split}: {len(rows)} clips selected, {len(names)} classes in the label map")

    os.makedirs(args.out_dir, exist_ok=True)
    run_cfg = dict(model=args.model, split=args.split, num_frames=args.num_frames, max_pixels=args.max_pixels,
                   load_4bit=args.load_4bit, per_class=args.per_class, limit=args.limit, seed=args.seed,
                   prompt=PROMPT, dry_run=args.dry_run)
    cfg_path = os.path.join(args.out_dir, "run_config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old != run_cfg:
            raise SystemExit(f"{args.out_dir} was created with different settings:\n  old: {old}\n  new: {run_cfg}\n"
                             "Use a new --out_dir or delete this folder.")
    json.dump(run_cfg, open(cfg_path, "w"), indent=2)

    bin_path = os.path.join(args.out_dir, "features.f32")
    idx_path = os.path.join(args.out_dir, "index.jsonl")
    meta_path = os.path.join(args.out_dir, "meta.json")

    model = processor = None
    if args.dry_run:
        n_layers, hidden = 6, 16
        layers = [n_layers // 2, 3 * n_layers // 4, n_layers]
        vid_tok = None
    else:
        first = sample_frame_paths(args.data_dir, args.split, rows[0], args.num_frames)[0]
        if not os.path.exists(first):
            raise SystemExit(f"Frame not found: {first}. Check --data_dir and the frame layout.")
        model, processor = load_model(args.model, args.load_4bit)
        n_layers = num_llm_layers(model)
        layers = [n_layers // 2, 3 * n_layers // 4, n_layers]
        hidden = int(model.get_input_embeddings().weight.shape[1])
        vid_tok = video_token_id(model, processor)
    meta = dict(layers=layers, hidden=hidden, pools=["mean_video_tokens", "last_token"])
    if os.path.exists(meta_path) and json.load(open(meta_path)) != meta:
        raise SystemExit(f"{meta_path} does not match the current model. Use a new --out_dir.")
    json.dump(meta, open(meta_path, "w"))
    row_bytes = 2 * len(layers) * hidden * 4

    # Resume: keep only clips whose features were fully written.
    done = set()
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        n_ok = min(len(lines), (os.path.getsize(bin_path) // row_bytes) if os.path.exists(bin_path) else 0)
        lines = lines[:n_ok]
        with open(idx_path, "w") as f:
            for d in lines:
                f.write(json.dumps(d) + "\n")
        if os.path.exists(bin_path):
            os.truncate(bin_path, n_ok * row_bytes)
        done = {d["key"] for d in lines}
        print(f"Resuming: {len(done)} clips already done.")

    rng = np.random.default_rng(0)
    errors = consecutive = 0
    t_start = time.time()
    with open(bin_path, "ab") as fbin, open(idx_path, "a") as fidx:
        for i, row in enumerate(rows):
            key = clip_key(row)
            if key in done:
                continue
            try:
                if args.dry_run:
                    feat = rng.standard_normal((2, len(layers), hidden)).astype(np.float32)
                else:
                    paths = sample_frame_paths(args.data_dir, args.split, row, args.num_frames)
                    feat = embed(model, processor, paths, args.max_pixels, layers, vid_tok)
                consecutive = 0
            except Exception as e:
                errors += 1
                consecutive += 1
                print(f"[{i + 1}] ERROR {key}: {type(e).__name__}: {e}")
                if consecutive >= 3:
                    raise SystemExit("Stopping: 3 clips in a row failed.")
                continue
            assert feat.shape == (2, len(layers), hidden), feat.shape
            fbin.write(feat.astype("<f4").tobytes())
            fbin.flush()
            fidx.write(json.dumps(dict(key=key, label=row["label"])) + "\n")
            fidx.flush()
            done.add(key)
            if (i + 1) % 50 == 0 or i < 2:
                rate = (time.time() - t_start) / max(len(done), 1)
                print(f"[{i + 1}/{len(rows)}] ok={len(done)} errors={errors} ~{rate:.1f}s/clip")
    print(f"Done: {len(done)} clips, {errors} errors. Features: shape ({len(done)}, 2, {len(layers)}, {hidden}) "
          f"in {args.out_dir}")


if __name__ == "__main__":
    main()