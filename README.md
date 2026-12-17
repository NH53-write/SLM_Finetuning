# SLM Finetuning: instruction-tuning a 400M model trained from scratch

Supervised fine-tuning (SFT) of a ~400M-parameter decoder-only language model that I pretrained from scratch in
[SLM_Pretraining](https://github.com/NH53-write/SLM_Pretraining). Training ran for 3 epochs on a filtered
smol-smoltalk chat dataset, mixed with 10% pretraining text as replay. It took about 2 hours on 2× NVIDIA L40S GPUs.

All training curves are in the public W&B project: [SLM-Finetune](https://wandb.ai/nirajhforg-na/SLM-Finetune).

## Results

The pretrained checkpoint (step 48,500) and the final SFT checkpoint (step 1,602), evaluated on identical data:

| Metric | Pretrained | After SFT |
|---|---|---|
| Chat loss on assistant tokens (full test split, 4.9M tokens) | 1.880 | **1.306** |
| Chat perplexity | 6.55 | **3.69** |
| Held-out pretraining-text loss (forgetting check) | 2.596 | 2.615 (+0.7%) |
| Probability of `<\|im_end\|>` at the end of each reference reply | ≈ 0 | **0.78** |
| Replies that end on their own (sampled, T = 0.7, ≤512 tokens) | 19% | **97%** |
| Replies stuck in a repetition loop (sampled) | 70% | **3%** |
| Replies that end on their own (greedy, ≤256 tokens) | 9% | 66% |
| HellaSwag `acc_norm` / ARC-Easy `acc` / ARC-Challenge `acc` | 0.392 / 0.618 / 0.265 | 0.397 / 0.605 / 0.266 |

- **The model learned the chat format and when to stop.** Before SFT it repeated the prompt until it hit the token
  limit. Afterwards it answers and ends nearly every sampled reply.
- **General knowledge was preserved.** Loss on held-out pretraining text rose by under 1%, and every benchmark change
  is within 1.4 standard errors (zero-shot, full validation/test sets).
- **Most of the gain came in epoch 1.** Validation loss (480-row W&B subset) went 1.868 → 1.321 → 1.290 → 1.285
  across the three epochs.
- **Answer quality is what you'd expect from 400M parameters.** Replies are fluent and on topic, but often contain
  factual errors, and the model sometimes ignores the instruction.

**Example** (prompt: *"Explain photosynthesis in two sentences."*, sampled at T = 0.7)

> **Pretrained:** Explain photosynthesis in two sentences.erestimated / Explain photosynthesis in two sentences. /
> How can we use a computer to monitor and analyze the performance of a company? / How can we use a computer to …
>
> **After SFT:** Photosynthesis is a process used by plants, algae, and some bacteria to convert light energy into
> chemical energy. This process primarily takes place in the chloroplasts of plant cells, where the energy from
> sunlight is used to split water molecules into oxygen and hydrogen. The oxygen is released into the atmosphere as a
> byproduct, while the hydrogen is used to produce glucose, which is the primary source of energy for plants.`<|im_end|>`

The reply is on topic and ends by itself, but it uses three sentences instead of two. All 106 prompts with both
models' replies are in [`generations.jsonl`](https://github.com/NH53-write/SLM_Finetuning/blob/feature/evals/eval_results_sampled512/generations.jsonl).
The full analysis is in [`0_sft_report.ipynb`](0_sft_report.ipynb).

## Repository layout

| Branch | Files | Contents |
|---|---|---|
| `main` | `0_sft_report.ipynb` | Run report: curves, samples, before/after evaluation |
| | `sft_script.py` | The training script used for the run |
| | `model_objects.py` | Model definition, identical to the pretraining repo's |
| [`feature/dataset_preparation`](https://github.com/NH53-write/SLM_Finetuning/tree/feature/dataset_preparation) | `filter_smoltalk.ipynb` | Filters smol-smoltalk (drops coding, math and long-context sources) |
| | `prepare_sft_data.py` | Tokenizes, masks and packs the data into fixed-length rows; samples replay rows |
| [`feature/main_run`](https://github.com/NH53-write/SLM_Finetuning/tree/feature/main_run) | `sft_script_w_comments.py` | The training script with line-by-line explanations and comparisons to pretraining |
| | `running_training_script.txt` | The commands used to start and resume training |
| [`feature/evals`](https://github.com/NH53-write/SLM_Finetuning/tree/feature/evals) | `sft_evaluation.py` (+ `_w_comments`) | Pretrained vs SFT evaluation: loss, generation, benchmarks |
| | `eval_results_greedy_decode/`, `eval_results_sampled512/` | Results, reports and every generated reply from both runs |

## How it works

### Model

The pretrained model, unchanged. See [SLM_Pretraining](https://github.com/NH53-write/SLM_Pretraining) for how it was
trained (48,500 steps, ~10.7B tokens of FineWeb-Edu and Cosmopedia, final validation loss 2.36).

| | |
|---|---|
| Parameters | ~400M (tied input/output embeddings) |
| Layers / width | 24 layers, d_model 1152 |
| Attention | 18 query heads, 6 KV heads (grouped-query attention), RoPE |
| Feed-forward | SwiGLU, hidden size 3072 |
| Context length | 1152 tokens |
| Tokenizer | `HuggingFaceTB/cosmo2-tokenizer` (vocab padded to 50,304) |

### Data

**1. Filtering** (`filter_smoltalk.ipynb`). Starting from [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
(460,341 train / 24,229 test conversations):

- Dropped `self-oss-instruct` entirely (Python coding tasks).
- Dropped `longalign` entirely (long-context tasks, far longer than the model's 1,152-token context).
- Removed conversations from `smol-magpie-ultra-short` and `openhermes-50k` that match a code/math regex
  (code fences, `def`, `import`, LaTeX, "equation", "derivative", …).

This leaves 336,298 train / 17,680 test conversations.

**2. Formatting and packing** (`prepare_sft_data.py`). Conversations use the ChatML format:

```
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
{answer}<|im_end|><|endoftext|>
```

- **Loss mask:** only assistant text, the `<|im_end|>` after each assistant turn and the final `<|endoftext|>` are
  trained on. User turns, role headers and separators are masked out.
- **Packing:** whole conversations are best-fit packed into rows of 1,153 tokens and never split across rows. Rows are
  padded with `<|endoftext|>` (masked). Conversations longer than one row are dropped rather than truncated, so a
  reply never loses its stop token.
- **Replay:** 10% of training rows are raw pretraining text (Cosmopedia and FineWeb-Edu), with every token trained on.
  This limits forgetting.
- **Held-out sets:** the SFT test split and 512 rows of pretraining text from shards never used in training, which
  serve as the forgetting monitor.

| Split | Rows | Tokens | Loss-target tokens |
|---|---|---|---|
| Train: SFT rows | 115,558 | 133.2M | 95.6M |
| Train: replay rows | 12,840 | 14.8M | 14.8M |
| **Train total** | **128,398** | **148.0M** | **110.4M** |
| Test (SFT only) | 5,981 | 6.9M | 4.9M |
| Held-out pretraining text | 512 | 0.59M | 0.59M |

Packing dropped 113,387 train conversations (34%) and 6,048 test conversations for being too long. Most of them
are multi-turn `smol-magpie-ultra-short` conversations. See [Limitations](#limitations-and-next-steps).

### Training

`sft_script.py` runs DDP on 2 GPUs with bf16 autocast and `torch.compile`.

**One loss for both kinds of rows.** SFT rows and replay rows go through the same masked cross-entropy. The summed
loss is divided by the number of loss-target tokens in the **whole global batch** (counted across all GPUs and
accumulation steps), so every target token carries equal weight. Otherwise a row with a short answer would count as
much as a row with a long one.

| Hyperparameter | Value |
|---|---|
| Global batch | 240 rows (30 per GPU × 4 accumulation steps × 2 GPUs) ≈ 276k tokens |
| Optimizer | AdamW (fused), weight decay 0.1 (none on norm weights), gradient clipping at 1.0 |
| Learning rate | Peak 5e-5, 50 warmup steps, cosine decay to 5e-6 over epochs 1–2; new cosine 5.0e-6 → 5.0e-7 in epoch 3 |
| Dropout | 0.1 |
| Steps | 534 per epoch × 3 epochs = 1,602 |
| Evaluation | Every 150 steps and at each epoch end: chat loss and pretraining loss on 480 held-out rows each, plus 4 sampled replies |
| Checkpoints | Every 250 steps, at each epoch end and at the end |
| Hardware | 2× NVIDIA L40S (RunPod), ~67.5k tokens/s, ~4.1 s per step |

**Two runs.** I planned 2 epochs, then added a third by resuming from the final checkpoint:

| W&B run | Steps | Learning rate | Wall time |
|---|---|---|---|
| [`true-fog-9`](https://wandb.ai/nirajhforg-na/SLM-Finetune/runs/vntc2bri) | 0 → 1,068 (epochs 1–2) | warmup, then cosine 5e-5 → 5e-6 | 82 min |
| [`upbeat-paper-10`](https://wandb.ai/nirajhforg-na/SLM-Finetune/runs/m2wajlp8) | 1,068 → 1,602 (epoch 3) | cosine 5.0e-6 → 5.0e-7 | 41 min |

The learning rate is computed from the step number and the command-line flags at every step; it isn't restored from
the checkpoint. The resume command therefore sets the schedule explicitly (see [Resuming](#3-train)).

### Evaluation

`sft_evaluation.py` loads each checkpoint and runs three groups of evals on identical data:

1. **Loss** (teacher-forced) on the entire SFT test split and the held-out pretraining text, broken down by token
   type: all targets, assistant text only, and the `<|im_end|>` stop token.
2. **Generation** on 106 prompts (100 held-out test prompts + 6 hand-written ones): stop rate, reply length, looping
   (more than 30% repeated 4-grams) and whether the model starts a new user turn on its own. Run once with greedy
   decoding and once with sampling.
3. **Zero-shot multiple choice**, scored by log-likelihood: HellaSwag (10,042), ARC-Easy (2,376), ARC-Challenge (1,172).

The loss metrics measure how well the model predicts a reference reply; the generation metrics measure what it does
when it writes its own. That is why P(`<|im_end|>`) at the exact reference end point (0.78) is lower than the share
of replies that end on their own (97%): a free-running reply gets many chances to stop.

## How to run

The scripts expect the RunPod layout used for the run (`/workspace/...`). Adjust the paths for your machine.

### Setup

Package versions weren't recorded. The run used Python 3.12 with:

```
torch (CUDA, bf16)  transformers  datasets  webdataset  wandb  numpy  tqdm
```

The scripts import the model as `model_objects`, so put the scripts from all branches in one folder next to it:

```bash
git clone https://github.com/NH53-write/SLM_Finetuning.git && cd SLM_Finetuning
git checkout origin/feature/dataset_preparation -- prepare_sft_data.py filter_smoltalk.ipynb
git checkout origin/feature/evals -- sft_evaluation.py
```

You also need the `cosmo2-tokenizer` saved locally (the scripts load it with `local_files_only=True`) and the
pretrained checkpoint from [SLM_Pretraining](https://github.com/NH53-write/SLM_Pretraining).

### 1. Filter the dataset

Download smol-smoltalk with `datasets` and `save_to_disk()` it to `/workspace/smoltalk_dataset/smoltalk_raw`, then run
`filter_smoltalk.ipynb`. It writes `/workspace/smoltalk_filtered`.

### 2. Build the packed training data

```bash
python prepare_sft_data.py --sft_dataset_path /workspace/smoltalk_filtered \
    --out_dir /workspace/sft_data --replay_fraction 0.10 \
    --replay_train_dirs /workspace/shards/cosmopedia_shards /workspace/shards/fineweb_shards \
    --replay_val_dirs /workspace/shards/shards_holdout/cosmopedia /workspace/shards/shards_holdout/fineweb
```

The replay directories hold the pretraining WebDataset shards. Defaults: `--context_length 1152` (must match the
training command), `--replay_eval_rows 512`, `--seed 123`.

### 3. Train

```bash
NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN torchrun --standalone --nproc_per_node=2 sft_script.py \
    --sft_data_dir /workspace/sft_data \
    --pretrained_model_path /workspace/checkpoints/checkpoints_2026-09-15/model_step_48500_final.pt \
    --save_model_to_path /workspace/checkpoints_sft \
    --num_epochs 2 --warmup_steps 50 \
    --eval_freq_steps 150 --eval_num_batches 8 --save_freq_steps 250 \
    --batch_size 30 --num_gpu_workers 2
```

`--nproc_per_node` is the number of GPUs. `--accumulation_steps` defaults to 4. `NCCL_P2P_DISABLE=1` was needed on
the RunPod L40S pod.

**Resuming for a third epoch:**

```bash
NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN torchrun --standalone --nproc_per_node=2 sft_script.py \
    --sft_data_dir /workspace/sft_data \
    --pretrained_model_path /workspace/checkpoints/checkpoints_2026-09-15/model_step_48500_final.pt \
    --save_model_to_path /workspace/checkpoints_sft \
    --max_steps 1602 --lr 0.0000050087 --decay_steps 534 \
    --eval_freq_steps 150 --eval_num_batches 8 --save_freq_steps 250 \
    --batch_size 30 --num_gpu_workers 2
```

- The script finds the latest checkpoint in `--save_model_to_path` and restores the weights, optimizer state and data
  position from it. `--pretrained_model_path` is ignored when a checkpoint exists.
- `--max_steps 1602` extends training to 3 epochs.
- `--decay_steps 534` starts a new cosine decay at step 1,068 (decay start = `max_steps − decay_steps`), and `--lr`
  sets its starting point to the LR where epoch 2 ended, so the LR doesn't jump. Keeping the original flags would
  stretch the old schedule over 1,602 steps and raise the LR from 5e-6 to about 1.7e-5 at step 1,068.

### 4. Evaluate

```bash
# Greedy decoding: loss, generation and benchmarks
python sft_evaluation.py \
    --pretrained /workspace/checkpoints/checkpoints_2026-09-15/model_step_48500_final.pt \
    --sft /workspace/checkpoints_sft/checkpoints_2026-10-07/model_step_1602.pt \
    --gen_max_new_tokens 256 --batch_size 16 \
    --out_dir /workspace/eval_results_greedy_decode

# Sampling: generation only
python sft_evaluation.py --skip_loss --skip_mc \
    --pretrained /workspace/checkpoints/checkpoints_2026-09-15/model_step_48500_final.pt \
    --sft /workspace/checkpoints_sft/checkpoints_2026-10-07/model_step_1602.pt \
    --gen_temperature 0.7 --gen_top_p 0.9 --gen_max_new_tokens 512 \
    --out_dir /workspace/eval_results_sampled512
```

Add `--smoke` for a tiny end-to-end check first. Each run writes `results.json`, `report.md` and `generations.jsonl`.

## Limitations and next steps

- **A third of the training conversations were never used,** and most were multi-turn. This is because packing drops conversations
  longer than 1,153 tokens. About two-thirds of `smol-magpie-ultra-short` (the only large multi-turn source) is that
  long, so the final data has far less multi-turn conversation than smol-smoltalk. Truncating at a turn boundary, or
  training with a longer context, would keep them.
- **Factual accuracy is weak.** This is a limit of a 400M model and its pretraining, not something SFT can fix.
- **The metrics don't measure answer quality.** Loss and stop rate show format and fluency, not correctness or
  helpfulness. An LLM judge or a chat benchmark would.
- **The third epoch added little:** 41 minutes for a 0.005 drop in validation loss. Two epochs are enough.
- **The in-training stop rate uses only 4 prompts,** too few to show a trend. The 106-prompt evaluation is the
  reference.
- **Next:** preference tuning (e.g. DPO) on top of this checkpoint to improve instruction following.
