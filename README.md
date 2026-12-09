# VLMs on MECCANO: from 3D-CNNs to vision-language models

**Status: work in progress.** An exploratory study of how an open vision-language model (VLM) compares with small, compressed 3D-CNNs for fine-grained worker-activity recognition in industrial assembly. The zero-shot baseline and a first few-shot LoRA run are done (below); the remaining rows are filled in as experiments finish.

Follows my earlier work on efficient video models for the same task:
- PDNet (VISAPP 2026): https://github.com/mscmalekbaba/PDNet
- Master's thesis code: https://github.com/mscmalekbaba/Master-Thesis-Resource-Efficient-PySlowFast

## Question

PDNet compresses X3D-M with pruning and distillation to 1.80M parameters and reaches 39.46% Top-1 on MECCANO. How does an open VLM do on the same task, what does it cost, and can it help train a small model?

1. **Zero-shot:** how far does a VLM get with no training, only a prompt?
2. **Few-shot adaptation:** how much does LoRA fine-tuning on a small fraction of the labelled clips help?
3. **Efficiency:** accuracy versus parameters, memory and latency, next to PDNet.
4. **Compression:** what does 4-bit quantization cost in accuracy, and can the VLM act as a teacher for a small student?

## Pipeline

The thesis pipeline (train, prune, distill, benchmark) carries over:

| Thesis (3D-CNN) | This repo (VLM) |
| --- | --- |
| Train X3D-M baseline | Zero-shot, then LoRA-adapt Qwen2.5-VL-3B |
| Structured pruning | 4-bit quantization of the VLM |
| Distillation from SlowFast | Distillation from the VLM into X3D-M |
| Benchmark params, FLOPs, CPU time | Same measurements for every model, one table |

To get soft labels from a text-generating model, each of the 61 classes gets a short code, and the VLM's probabilities over the code tokens (one forward pass) serve as the teacher distribution.

## Setup

- **Model:** Qwen2.5-VL-3B-Instruct (a newer small Qwen-VL model if it is a drop-in swap).
- **Data:** MECCANO action recognition, 61 classes, same train/test split as PDNet. The dataset is not included; request access from the [dataset authors](https://github.com/fpv-iplab/MECCANO).
- **Zero-shot protocol:** each clip is sampled to 16 frames (max 200,704 pixels per frame) and the model is asked to choose one action from the fixed list of 61 classes. The answer is mapped to a class (exact, contained or fuzzy match), and Top-1 accuracy is computed.
- **Adaptation:** LoRA fine-tuning on a class-balanced subset of the training clips, with the same prompt and answer format as zero-shot (details below).
- **Metrics:** Top-1 and mean per-class accuracy, parameters, GPU memory, latency per clip.

## Results

| Model | Training | Top-1 (%) | Mean per-class (%) | Params (M) | Latency / clip |
| --- | --- | --- | --- | --- | --- |
| Majority class (`check_booklet`) | none | 27.34 | n/a | n/a | n/a |
| Random guess | none | 1.64 | 1.64 | n/a | n/a |
| X3D-M, pruned + KD (PDNet) | full train set | 39.46 | 10.95 | 1.80 | n/a |
| Qwen2.5-VL-3B | zero-shot, 16 frames | 5.28 | 3.23 | ~3000 | 2.6 s (T4, 7.9 GB peak) |
| Qwen2.5-VL-3B | LoRA, 566 clips (11% of train), 16 frames | 11.99 | 17.50 | ~3000 (+29.9 LoRA) | 2.6 s (T4, 7.9 GB peak) |
| Qwen2.5-VL-3B, 4-bit | LoRA, few-shot | TBD | TBD | ~3000 | TBD |
| X3D-M student | distilled from VLM | TBD | TBD | 3.09 | TBD |

PDNet numbers are from the thesis (Table 5.5). Latency is measured on different hardware, so compare orders of magnitude, not exact values. The zero-shot and LoRA runs each cover 2,820 of the 2,823 test clips (3 clips could not be processed); in each run 6 answers could not be mapped to a class. The test split contains 60 of the 61 classes, so mean per-class accuracy is averaged over 60.

### Zero-shot findings

- Zero-shot Qwen2.5-VL-3B is well above random guessing (5.3% vs 1.6%) but far below always predicting the majority class (27.3%) and far below PDNet (39.5%).
- The model collapses onto a few answers. Two "take ... bar" answers make up about 69% of all predictions (`take_red_angled_perforated_bar` 1441 of 2820, `take_red_perforated_junction_bar` 510). Most other classes are almost never predicted.
- Likely causes (not yet tested): a strong prior toward the first object-like answer, and no way for the model to tell similar fine-grained actions apart from a first-person view. Checking whether the answer depends on the order of the class list is a planned control.
- This is a legitimate baseline: it shows that adaptation, not prompting, is needed on this task.

### LoRA setup

- **Training data:** at most 10 clips per class, chosen at random with a fixed seed: 566 of 5,057 training clips (11.2%), all 61 classes.
- **What is trained:** LoRA adapters (rank 16, alpha 32, dropout 0.05) on the attention and MLP projections of all 36 language-model layers: 29.9M trainable parameters (0.79% of the model). The vision encoder and all base weights stay frozen.
- **Task:** the zero-shot prompt (16 frames + the list of 61 classes); the loss is on the answer tokens only (class name + end token). Training frames are randomly jittered within 16 equal segments of the clip; evaluation uses evenly spaced frames.
- **Optimisation:** 3 epochs, effective batch 8 (gradient accumulation), AdamW, learning rate 1e-4 with 5% warm-up and cosine decay, gradient clipping at 1.0.
- **Model selection:** after every epoch, on a class-balanced validation subset (235 clips, at most 5 per class), by mean per-class accuracy. Best: epoch 3 (validation top-1 26.38%, mean per-class 24.64%). The test split was evaluated once, with that adapter merged into the base weights, using the zero-shot evaluation script.
- **Hardware:** one T4 (16 GB) in fp16, about 8.3 s per training clip, 11.3 GB peak. fp16 can overflow in the language model; an overflow guard (clamping ±inf to the fp16 maximum, a no-op for finite values) and skipping non-finite clips kept training stable (3 clips skipped in total).

### LoRA findings

- **Mean per-class accuracy rises from 3.2% (zero-shot) to 17.5%, above PDNet's 10.95%,** with 11% of the training labels and no change to inference cost (same latency and memory as zero-shot, since the adapter is merged).
- **Top-1 (12.0%) is below PDNet (39.5%) and below the majority-class baseline (27.3%).** The training subset is class-balanced, so the model learns roughly equal class priors, while the test split is long-tailed (`check_booklet` alone is 27% of the clips). `check_booklet` is not among the 10 most frequent predictions. PDNet, trained on the natural distribution, shows the opposite pattern: high top-1, low mean per-class.
- **The collapse seen in zero-shot is gone:** the most frequent prediction (`align_objects`) covers 246 of 2,820 clips (8.7%), compared with 51% for the top zero-shot answer.
- **Validation overestimated test accuracy** (24.6% vs 17.5% mean per-class): the validation subset is small (about ±2.8 points of sampling error) and was also used to pick the epoch.

## Plan

Core (first):
- [x] Data loader: MECCANO clips to frames
- [x] Zero-shot evaluation script and prompt
- [x] Zero-shot results table (full test split, 16 frames)
- [ ] Error analysis (which classes fail) and prompt-order control
- [x] LoRA fine-tuning on a small subset (10 clips per class)
- [ ] Prior (logit) correction for the class-balanced training subset
- [ ] LoRA with 20 clips per class (accuracy versus number of labels)
- [ ] Efficiency measurements

Next:
- [ ] 4-bit quantization of the adapted VLM
- [ ] Distillation from the VLM into X3D-M

Future work:
- [ ] Temporal grounding on longer MECCANO videos: ask when an action happens and compare the predicted time range with the annotated segment (temporal IoU)

## Repository layout (planned)

```
configs/    prompts and experiment settings
src/        data loading, inference, LoRA training, distillation, evaluation
results/    raw predictions and metrics (CSV/JSON)
```

## Limitations

Single runs (one seed, one training subset), no confidence intervals yet. MECCANO is long-tailed and egocentric, which is hard for general-purpose VLMs; low zero-shot numbers are expected and are part of the finding.

## Acknowledgements

[Qwen-VL](https://github.com/QwenLM/Qwen2.5-VL), [MECCANO](https://github.com/fpv-iplab/MECCANO).
