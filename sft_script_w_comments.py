"""
Instruction fine-tuning for the 400M SLM (adapted from the pretraining script).

Data comes from prepare_sft_data.py: fixed-length packed rows (context_length + 1 tokens) plus a 0/1 loss mask.
SFT rows have the mask on assistant tokens only; replay rows (cosmopedia / fineweb-edu) have the mask on everywhere,
so ONE masked cross-entropy handles both kinds of data.

Unchanged from pretraining (copied verbatim): async checkpoint writer, latest-checkpoint finder,
per-layer param/grad wandb logging, WSD learning-rate function.
"""
import os
import io
import re
import glob
import json
import signal
import logging
import math
import argparse
import threading
import contextlib
import traceback
import time
import numpy as np
from datetime import date, timedelta

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
import wandb

from model_objects import GPTModel


import torch._dynamo
torch._dynamo.config.optimize_ddp = False
# The dynamo compiler crashes as it finds a higher order operation (gradient checkpointing) in the graph
# Not optimizing DDP so that torch.compile compiles the transformer blocks and lets standard DDP handle the cross-GPU gradient syncing

logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Unchanged helpers from the pretraining script (copied verbatim below)
# ---------------------------------------------------------------------------

checkpoint_threads = []

def save_checkpoint_async_local(state_dict, checkpoint_dir, relative_path):             # Identical to the function in the pretraining script
    # 1. Serialize synchronously to an in-memory buffer (keeps the same "snapshot the state, then
    #    write in the background" behavior as before, so training isn't blocked on the disk write)
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)

    destination_path = os.path.join(checkpoint_dir, relative_path)

    # 2. Define the background write to the network volume
    def write_to_disk():
        try:
            os.makedirs(os.path.dirname(destination_path), exist_ok=True)

            # Reset buffer pointer to the beginning before reading
            buffer.seek(0)

            # Write to a temp file first, then atomically rename -- avoids leaving a truncated/corrupt
            # checkpoint behind if the pod is killed mid-write.
            tmp_path = destination_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(buffer.read())
            os.replace(tmp_path, destination_path)

            logging.info(f"\n[Async Saver] Successfully wrote checkpoint to {destination_path}")

        except Exception as e:
            logging.error(f"\n[Async Saver] Error saving checkpoint to {destination_path}: {e}")

    # 3. Launch the thread
    thread = threading.Thread(target=write_to_disk)
    thread.start()
    checkpoint_threads.append(thread)   # Tracking the threads that are writing to disk


_CHECKPOINT_STEP_PATTERN = re.compile(r"model_step_(\d+)\.pt$")

def find_latest_checkpoint(checkpoint_dir):
    """
    Scans save_model_to_path for the highest-step checkpoint across all
    checkpoints_<date> run folders, and returns its local path (or None if
    no checkpoints exist yet).
    """
    if not os.path.isdir(checkpoint_dir):
        return None

    pattern = os.path.join(checkpoint_dir, "checkpoints_*", "model_step_*.pt")

    best_path = None
    best_step = -1

    for path in glob.glob(pattern):
        match = _CHECKPOINT_STEP_PATTERN.search(path)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_path = path

    return best_path


_LAYER_PARAM_PATTERN = re.compile(r"trf_blocks\.(\d+)\.")


def _classify_param(name):
    """
    Buckets a parameter name into (layer_label, component) for grouped
    param/grad logging, matching the attention/ffn/norm taxonomy used in
    reporting. e.g. "trf_blocks.5.att.W_query.weight" -> ("layer5", "attention")
    """
    layer_match = _LAYER_PARAM_PATTERN.search(name)
    layer_label = f"layer{layer_match.group(1)}" if layer_match else "global"

    if ".att." in name:
        component = "attention"
    elif ".ff." in name:
        component = "ffn"
    elif "norm" in name:
        component = "norm"
    elif "tok_emb" in name:
        component = "embedding"
    elif "out_head" in name:
        component = "lm_head"
    else:
        component = "other"

    return layer_label, component


def log_param_and_grad_stats(raw_model, global_step, log_histograms=False):
    # This function is identical to the one used in pretraining

    """
    Logs per-layer, per-component param and grad stats to wandb, pooled over every
    parameter in the group (e.g. attention = W_query + W_key + W_value + out_proj).
    Call after backward() and before zero_grad(), on rank 0 only.
    """
    groups = {}   # (kind, prefix) -> running sums

    # def accumulate(kind, prefix, t):
        #     t = t.detach().double()         # The double() here and (t * t) below both make fp64 copies of every tensor
        #     g = groups.setdefault((kind, prefix), {"n": 0, "sum": 0.0, "sumsq": 0.0, "absmax": 0.0})
        #     g["n"] += t.numel()
        #     g["sum"] = g["sum"] + t.sum()
        #     g["sumsq"] = g["sumsq"] + (t * t).sum()
        #     g["absmax"] = torch.maximum(torch.as_tensor(g["absmax"], device=t.device), t.abs().max())
    ##$ Replaced the above commented-out method with the below method

    def accumulate(kind, prefix, t):
        t = t.detach()              
        g = groups.setdefault((kind, prefix), {"n": 0, "sum": 0.0, "sumsq": 0.0, "absmax": 0.0})
        g["n"] += t.numel()
        g["sum"] = g["sum"] + t.sum().double()
        g["sumsq"] = g["sumsq"] + torch.linalg.vector_norm(t).double() ** 2
        g["absmax"] = torch.maximum(torch.as_tensor(g["absmax"], device=t.device),
                                    torch.linalg.vector_norm(t, ord=float("inf")))

    log_dict = {"global_step": global_step}

    for name, param in raw_model.named_parameters():
        layer_label, component = _classify_param(name)
        prefix = f"{layer_label}/{component}"

        accumulate("params", prefix, param.data)
        if param.grad is not None:
            accumulate("grads", prefix, param.grad)

        if log_histograms:
            # histograms stay per parameter: key by the full name so nothing is overwritten
            log_dict[f"params_hist/{name}"] = wandb.Histogram(param.data.float().cpu().numpy())
            if param.grad is not None:
                log_dict[f"grads_hist/{name}"] = wandb.Histogram(param.grad.float().cpu().numpy())

    for (kind, prefix), g in groups.items():
        n = g["n"]
        mean = g["sum"] / n
        var = (g["sumsq"] / n - mean * mean).clamp_min(0.0)
        log_dict[f"{kind}/{prefix}/mean"] = mean.item()
        log_dict[f"{kind}/{prefix}/std"] = var.sqrt().item()
        log_dict[f"{kind}/{prefix}/abs_max"] = g["absmax"].item()
        log_dict[f"{kind}/{prefix}/norm"] = g["sumsq"].sqrt().item()   # L2 norm of the whole group

    wandb.log(log_dict)


def get_lr_wsd(step, max_steps, peak_lr, warmup_steps, decay_steps, min_lr_ratio=0.1, decay_style="linear"):
    # WSD: Warmup-Stable-Decay Learning Rate
    # This function is identical to the one used in pretraining

    # Phase 1: linear warmup
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = max(warmup_steps, max_steps - decay_steps)

    # Phase 2: stable — flat at peak_lr for the bulk of training
    if step < decay_start:
        return peak_lr

    # Phase 3: decay to min_lr over the final decay_steps
    progress = (step - decay_start) / max(1, max_steps - decay_start)
    progress = min(progress, 1.0)
    min_lr = peak_lr * min_lr_ratio

    if decay_style == "cosine":
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak_lr - min_lr) * cosine_factor
    else:  # linear
        return peak_lr - (peak_lr - min_lr) * progress


# ---------------------------------------------------------------------------
# 1. Data: static packed rows + deterministic per-epoch ordering
# ---------------------------------------------------------------------------
class PackedRows(Dataset):
    """Rows of (context_length + 1) tokens plus a 0/1 loss mask, memory-mapped from prepare_sft_data.py output."""

    def __init__(self, tokens_path, mask_path):
        self.tokens = np.load(tokens_path, mmap_mode="r")
        self.mask = np.load(mask_path, mmap_mode="r")
        # The mask contains 0s and 1s, with 1 for the assistant's answer. Both token and mask need to be of the same shape, as the mask is
        # used to block out the expected answer in the conversation. Both variables have the shape (N_rows, context_length + 1). This is for SFT rows.
        # Replay rows, are plain pretraining text cut into row_len chunks, with np.ones_like(tokens) as the mask, so every token is trained on.
        # mmap_mode = 'r' means the arrays aren't loaded into RAM. Any row i can be read in O(1) from disk. 
        
        assert self.tokens.shape == self.mask.shape, "tokens/mask shape mismatch"

    def __len__(self):
        return self.tokens.shape[0]         # This is returning the number of rows

    def __getitem__(self, i):
        return (torch.from_numpy(self.tokens[i].astype(np.int64)),      
                torch.from_numpy(self.mask[i].astype(np.bool_)))


def make_epoch_batches(n_rows, epoch, seed, batch_size, accum, world_size, rank,
                       steps_per_epoch, start_step_in_epoch):
    """
    Deterministic shuffle for `epoch`. Optimizer step s consumes rows [s*G, (s+1)*G) of the permutation (G = global batch
    in rows), split into `accum` micro-batches x `world_size` ranks x `batch_size` rows. Returns this rank's micro-batches
    (lists of row indices) from `start_step_in_epoch` onward -- so resuming mid-epoch is just an index slice,
    with no need to fast-forward through the data.
    """
    g = batch_size * accum * world_size                 # g is the global batch size (batch_size * accumulation steps * num of GPUs)
    perm = np.random.default_rng(seed + epoch).permutation(n_rows)[: steps_per_epoch * g]                 # rng in default_rng stands for random number generator. Output var shape: (steps_per_epoch * g,)
    perm = perm.reshape(steps_per_epoch, accum, world_size, batch_size)[start_step_in_epoch:, :, rank, :]       # Output shape (after selecting the rank in the index): (steps_remaining, accum, batch_size)
    return [mb.tolist() for step in perm for mb in step]                # Output shape is [steps_remaining × accum, batch_size]

    # Shuffling by seed+epoch gives each epoch a different order (which is required), but the same order on every rank and every rerun
    # steps_per_epoch * g is used to drops rows that are not going to be consumed in this epoch.
    # permutation returns the integers 0 to n_rows-1 in shuffled order. These are row indices. 
    # The perm.reshape has the return shape [step, accum, rank, batch]. It also indexes by start_step_in_epoch (in case the SFT is resuming mid epoch) and rank.
    # The output list has length steps_remaining * accum, each element a list of batch_size row indices (the list comprehension is flattening the first two dims)
    # This function is only returning indices. The next function passes these index lists as batch_sampler.

def make_epoch_loader(ds, batches, num_workers):
    return DataLoader(ds, batch_sampler=batches, num_workers=num_workers, pin_memory=True,
                      prefetch_factor=8 if num_workers > 0 else None)


# ---------------------------------------------------------------------------
# 2. Loss (one function for SFT rows and replay rows) and evaluation
# ---------------------------------------------------------------------------
def masked_token_losses(input_batch, target_batch, target_mask, model):
    """
    Per-token cross-entropy, 0 where target_mask is False. SFT rows have mask=1 only on assistant tokens (+ stop tokens);
    pretraining replay rows have mask=1 everywhere, so they reduce to the ordinary next-token loss.
    Returns a (B, T) tensor; the caller decides how to normalize (see the training loop).
    """
    targets = target_batch.masked_fill(~target_mask, -100)              # Wherever the mask evaluates to False, replaces that to -100; this number (-100) is chosen as it can never be a token number
    # target_mask must be the shifted mask (mask[:, 1:]) to line up with target_batch

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_batch)
        loss_tok = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="none"        # reduction='none' prevents pytorch from averaging or summing the losses, returning individual loss tensors 
        )
    return loss_tok.view(targets.shape)
    # In SFT rows, the number of unmasked tokens depends on the length of the question and the length of the expected answer.
    # In replay rows (and pretraining in general), every token contributes to the loss. But since the num of unmasked tokens varies from one row to the next in SFT,
    # the average loss cannot be calculated against the length of the sequence. It is calculated in train_sft below.


@torch.no_grad()                # Adding a no_grad decorator here; in the pretraining script, this is achieved by using "with torch.no_grad()"
def evaluate_rows(raw_model, tokens_arr, mask_arr, device, batch_size, num_batches, rank, world_size):
    """
    Mean loss per target token over (up to) num_batches * batch_size rows *per rank*; rows are sharded across ranks
    and the sums are all-reduced, so EVERY rank must call this. Uses raw_model (no DDP wrapper), so there is no
    forward-pass collective -- the only collective is the final all_reduce.
    """
    raw_model.eval()
    idx = np.arange(rank, tokens_arr.shape[0], world_size)          # This gives rank 0 rows 0, W, 2W, …, rank 1 rows 1, W+1, …, and so on. All of these get concatenated to a flat, 1-D numpy array

    if num_batches > 0:
        idx = idx[: num_batches * batch_size]

    loss_sum = torch.zeros((), device=device)               # The output is a tensor of size zero
    tok_sum = torch.zeros((), device=device)

    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]                           # Getting one batch of indices

        # tokens and masks are fetched for the selected indices
        tokens = torch.from_numpy(tokens_arr[b].astype(np.int64)).to(device)                # torch.from_numpy creates a torch tensor from a numpy array
        mask = torch.from_numpy(mask_arr[b].astype(np.bool_)).to(device)                    # Shape of both tokens and mask is [len(b), context_length + 1]

        loss_tok = masked_token_losses(tokens[:, :-1], tokens[:, 1:], mask[:, 1:], raw_model)
        # The above function accepts (input_batch, target_batch, target_mask, model). The slicing is done so that target_batch and target_mask have the same shape.
        # All three tensors, input_batch, target_batch, and target_mask, also have the same shape.

        loss_sum += loss_tok.sum()                      # Summing loss for this batch
        tok_sum += mask[:, 1:].sum()                    # Since mask contains 0s and 1s, this is getting the number of target tokens in the current batch.

    stats = torch.stack([loss_sum, tok_sum])            # These two values need to be stacked as dist.all_reduce() only accepts pytorch tensors
    dist.all_reduce(stats)                              # After this operation, stats contains the same values on all four ranks. dist.all_reduce() sums tensors across ranks by default.
    raw_model.train()

    return (stats[0] / stats[1].clamp(min=1)).item()        # Every rank gets the same result from the division operation
    # clamp(min=1) replaces stats[1] with max(stats[1], 1) and avoids division by zero. Usually stats[1], which is tok_sum, is much higher than 1.
    # Calling item() converts the one-element tensor into a python float. It also copies the value from the GPUs to the CPU memory. This requires a GPU-CPU synchronization. 

    # Note: This function produces the same eval set every time it is called, unlike evaluate_model() in the pretraining script


def build_chat_prompt_ids(tok, user_text):
    """Same pieces/BPE boundaries as prepare_sft_data.make_encoder, ending right after 'assistant\\n'."""
    im_start, im_end = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    return [im_start] + enc("user\n") + enc(user_text) + [im_end] + enc("\n") + [im_start] + enc("assistant\n")
# The above function is building a Chat-ML style prompt for one user turn, stopping exactly where the assistant's reply should begin.
# It is building:
# <|im_start|>user
# {user_text}<|im_end|>
# <|im_start|>assistant
# It is building these tokens from pieces, as BPE could merge across pieces. The "\n" might end up at the end of 'user' or the beginning of 'user_text'
# It ends with 'assistant', as the loss-masked tokens appear after this.


@torch.no_grad()
def generate_chat_sample(raw_model, tok, device, user_text, context_length, max_new_tokens=150, temperature=0.8):
    """Samples a reply. Returns (text, stopped) where `stopped` is True if the model emitted <|im_end|>/<|endoftext|>."""
    raw_model.eval()
    #stop_ids = set(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    stop_ids = set(tok.convert_tokens_to_ids(["<|endoftext|>"]))                # Only checking for endoftext, as the fine-tuning data has that token after im_end.
    ids = torch.tensor(build_chat_prompt_ids(tok, user_text), device=device).unsqueeze(0)           # The unsqueeze(0) is converting a tensor of shape (N,) to a (1, N) tensor
    prompt_len = ids.shape[1]
    stopped = False
    
    for _ in range(max_new_tokens):
        if ids.shape[1] >= context_length:                  # Stop if the sequence has reached the context length
            break
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):              # Getting logits in mixed precision
            logits = raw_model(ids)                                                 # logits has the shape (batch, current_len_of_ids, vocab_size)
        probs = torch.softmax(logits[:, -1, :].float() / temperature, dim=-1)       # The slice [:, -1, :] picks the last token's predictions (raw logit values for each word in the vocab)
        # These are the (raw) prob of the next token. The entire batch dimension is also selected, but this is just 1 here. It works for multiple batches too.

        next_token = torch.multinomial(probs, num_samples=1)                        # torch.multinomial samples a random index from the given probability distribution
        ids = torch.cat((ids, next_token), dim=1)
        if next_token.item() in stop_ids:                           # Even if torch.isin(stop_ids).any() is used (where stop_ids is a pytorch tensor), the if statement calls a bool() on the tensor, which requires a GPU-CPU sync
            stopped = True
            break
    raw_model.train()
    return tok.decode(ids[0, prompt_len:].tolist(), skip_special_tokens=False), stopped         # ids[0, prompt_len:].tolist() is only selecting the newly generated tokens in this batch. 
    # tok.decode() converts integer tokens into text string, while keeping special tokens such as <|endoftext|>


EVAL_PROMPTS = [
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
    "Write a short email asking my manager for a day off next Friday.",
    "Give me three tips for studying effectively.",
]


def run_eval(raw_model, eval_sets, tokenizer, device, args, global_rank, world_size, global_step, epoch):
    """Called on ALL ranks (collectives inside evaluate_rows). However, only rank 0 is used to generate samples and logs."""
    metrics = {}
    t_tokens, t_mask = eval_sets["test"]
    metrics["eval/val_loss"] = evaluate_rows(raw_model, t_tokens, t_mask, device, args.batch_size,
                                             args.eval_num_batches, global_rank, world_size)
    metrics["eval/val_perplexity"] = math.exp(min(metrics["eval/val_loss"], 50))                # Selecting the min between the val_loss and 50 to prevent an overflow error (which can happen with high loss values in the initial stages)

    if "replay_val" in eval_sets:               # general LM loss on held-out pretraining text: the forgetting monitor (this is to prevent the model from forgetting pretraining)
        r_tokens, r_mask = eval_sets["replay_val"]
        metrics["eval/pretrain_val_loss"] = evaluate_rows(raw_model, r_tokens, r_mask, device, args.batch_size,
                                                          args.eval_num_batches, global_rank, world_size)

    if global_rank == 0:                       # The number of prompts is small, so it isn't worth splitting the work across GPUs
        # with prompt and answer lengths varying, and all_gather_object (can't use all_reduce as we're collecting strings) moving results through the CPU, there are more complications 
        table_data, n_stopped = [], 0

        for prompt in EVAL_PROMPTS:
            text, stopped = generate_chat_sample(raw_model, tokenizer, device, prompt, args.context_length)
            n_stopped += int(stopped)                   # 'stopped' is a boolean
            table_data.append([global_step, prompt, text, stopped])
        
        metrics["eval/stop_rate"] = n_stopped / len(EVAL_PROMPTS)       # did the model learn to end its answers?
        metrics["eval/samples"] = wandb.Table(
            columns=["Global Step", "Prompt", "Generated Output", "Stopped"], data=table_data)
        metrics["global_step"] = global_step
        metrics["epoch"] = epoch
        wandb.log(metrics)
        logging.info(f"[Eval] step={global_step} " +
                     " ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in metrics.items() if isinstance(v, float) and k.startswith("eval/")))


# ---------------------------------------------------------------------------
# 3. Checkpoint / resume helpers (SFT version)
# ---------------------------------------------------------------------------
def resolve_resume_path(args):
    """
    --resume_from (explicit) wins; otherwise the highest-step checkpoint in --save_model_to_path (the SFT
    checkpoint dir -- NOT the pretraining one). If neither exists, fine-tuning starts from the pretrained weights.
    """
    if args.resume_from:
        logging.info(f"Using explicitly provided --resume_from: {args.resume_from}")
        return args.resume_from
    latest = find_latest_checkpoint(args.save_model_to_path)
    if latest:
        logging.info(f"Auto-detected latest SFT checkpoint: {latest}")
    else:
        logging.info("No SFT checkpoints found; starting from the pretrained weights.")
    return latest


def _clean_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k.replace("_orig_mod.", "")] = v
    return out


def build_optimizer(raw_model, lr, weight_decay, embedding_lr_mult):
    """
    One base LR for the whole network (see notes in the chat reply). Differences from the pretraining optimizer:
    removed weight decay for norm weights/biases, and an optional LR multiplier for the token embedding (default 1.0 = off).
    """
    decay, no_decay, emb = [], [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if "tok_emb" in name:               # Since the output head and the embedding model share weights, the higher LR applies to the output head too.
            emb.append(p)                   # Note: the embedding layer gets gradients from two places, which are added and the layer is updated once.
        elif p.ndim < 2 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if emb:
        groups.append({"params": emb, "weight_decay": weight_decay, "lr_mult": embedding_lr_mult})
    return torch.optim.AdamW(groups, lr=lr, fused=True)

# The pretrained model doesn't have biases, but it does have RMSNorm. Makes sense to remove weight decay for norms (and have the option to do it for biases)
# The embedding weights get their own group, because the the ChatML tokens <|im_start|> and <|im_end|> may never have appeared in the pretraining data. 
# With weight tying, the logits for these tokens would have been pushed down by backpropagation. If weight tying was not being used, their embedding rows
# would still be near their random initial values. In both scenarios, a higher learning rate helps those rows learn faster. 
# However, due to weight tying, the output layer's learning rate is being increased. This could lead to forgetting if embedding_lr_mult is high.
# A lower multiplier does the opposite: it protects the pretrained token representations from being changed too much.


def make_state(raw_model, optimizer, global_step, epoch, step_in_epoch, tokens_consumed, kind,
               steps_per_epoch, global_batch_rows, train_rows):
    return {
        "global_step": global_step,
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "kind": kind,                        # periodic | epoch_end | final
        "tokens_consumed": tokens_consumed,
        "steps_per_epoch": steps_per_epoch,
        "global_batch_rows": global_batch_rows,
        "train_rows": train_rows,
        "model_state_dict": raw_model.state_dict(),     # plain keys, no wrapper prefixes
        "optimizer_state_dict": optimizer.state_dict(),
    }


# ---------------------------------------------------------------------------
# 4. Training loop (DDP + gradient accumulation, token-normalized masked loss)
# ---------------------------------------------------------------------------
def train_sft(model, raw_model, train_ds, eval_sets, optimizer, device, tokenizer, args, global_rank,
              world_size, date_today, start_step, tokens_consumed_init, steps_per_epoch, max_steps):
    model.train()
    A, B = args.accumulation_steps, args.batch_size         # B is num of rows in each micro-batch on each GPU; A is th num of micro-batches per optimizer step
    context_length = args.context_length
    global_batch_rows = B * A * world_size
    tokens_per_step = B * context_length * world_size * A
    train_rows = len(train_ds)
    # Note that a single SFT row might have more than one conversation, whereas a replay row holds one row_len chunk of pretraining text

    global_step = start_step
    tokens_consumed = tokens_consumed_init
    saved_steps = set()          # one file per step: periodic / epoch-end / final saves landing on the same step are deduped
    rolling_step_times, rolling_token_counts = [], []

    def save_ckpt(kind, epoch, step_in_epoch):
        if global_step in saved_steps:
            return
        saved_steps.add(global_step)
        state = make_state(raw_model, optimizer, global_step, epoch, step_in_epoch, tokens_consumed, kind,
                           steps_per_epoch, global_batch_rows, train_rows)
        save_checkpoint_async_local(state, args.save_model_to_path,
                                    f"checkpoints_{date_today}/model_step_{global_step}.pt")

    if global_step >= max_steps:
        logging.info(f"global_step {global_step} >= max_steps {max_steps}: nothing left to train.")
        return

    if not args.skip_eval_at_start and start_step == 0:             # Only runs on step zero
        run_eval(raw_model, eval_sets, tokenizer, device, args, global_rank, world_size, 0, 0)

    try:
        while global_step < max_steps:
            epoch = global_step // steps_per_epoch          # floor division returns whole-number quotient
            step_in_epoch = global_step % steps_per_epoch       # modulo operator returns the remainder
            if global_rank == 0:
                logging.info(f"=== Epoch {epoch + 1} | resuming at step_in_epoch={step_in_epoch}/{steps_per_epoch} ===")

            batches = make_epoch_batches(train_rows, epoch, args.seed, B, A, world_size, global_rank,
                                         steps_per_epoch, step_in_epoch)
            loader_iter = iter(make_epoch_loader(train_ds, batches, args.num_gpu_workers))

            while step_in_epoch < steps_per_epoch and global_step < max_steps:
                step_start = time.perf_counter()
                wait_start = time.perf_counter()

                # ---- fetch this step's micro-batches and count loss-target tokens across the *whole* global batch ----
                micro = []
                for _ in range(A):
                    tokens, mask = next(loader_iter)
                    micro.append((tokens.to(device, non_blocking=True), mask.to(device, non_blocking=True)))
                dataloader_wait_s = time.perf_counter() - wait_start

                n_valid = sum(m[:, 1:].sum() for _, m in micro).float()     # Here, 'm' has the shape (B, context_length + 1)
                # m[:, 1:] keeps all rows, but starts each with the second column (dropping column 0). This is because we only use the masks of second column onwards.
                dist.all_reduce(n_valid)          # This gets the total loss-target tokens in this optimizer step, all ranks put together; the default op of dist.all_reduce is SUM
                # Since this function is running on each rank, each GPU knows its num of valid tokens. The all_reduce is summing that number.

                # Initializing a torch tensor to log [sft_loss_sum, sft_tokens, replay_loss_sum, replay_tokens]
                stats = torch.zeros(4, device=device)

                for j, (tokens, mask) in enumerate(micro):      # This loop has the same num of steps as for _ in range(A). Both have num of iters equal to accum_steps
                    input_batch, target_batch, target_mask = tokens[:, :-1], tokens[:, 1:], mask[:, 1:]     # tokens and mask line up

                    with model.no_sync() if j < A - 1 else contextlib.nullcontext():        # This doesn't allow DDP's gradient synchronization in all but the last step of gradient accumulation.
                        # During forward(), DDP builds the backward execution plan/autograd hooks based on the flag (read further). When no_sync() is active (flag require_backward_grad_sync=False),
                        # DDP skips attaching gradient-synchronization hooks to the backward pass so gradients simply accumulate locally in grad. 
                        # During backward(), autograd walks the graph created in forward() and triggers whatever hooks were already created.
                        # If forward() runs without model.no_sync() but backward() runs with no_sync(), backward() will still trigger DDP's cross-GPU gradient all-reduce hooks.

                        # Also, the same context selection if statement is used in the pretraining script too. It is also important to use the DDP-wrapped model here, and use raw_model for eval and generation.

                        loss_tok = masked_token_losses(input_batch, target_batch, target_mask, model)       # This is the forward pass. This needs to be inside the context management if condition. 
                        # Putting forward() inside the context manager is necessary because DDP decides whether to register gradient all-reduce hooks on the autograd graph during the forward pass, not during .backward()
                        
                        row_sums = loss_tok.sum(dim=1)
                        # loss_tok is the raw, total loss for the rows in this micro batch. It doesn't count num of valid tokens, or if the rows were sft/replay.
                        # Normalize by the total target tokens of the whole global batch (not per micro-batch), so every token counts equally no matter how many target tokens its 
                        # micro-batch happened to contain. DDP averages gradients over ranks, hence the * world_size.

                        loss = row_sums.sum() * world_size / n_valid        # n_valid is the sum of loss-target tokens across all GPUs (since dist.all_reduce(n_valid) ran before this loop)
                        # The other strategy would be divide each rank's loss by its num of valid tokens, and then average that loss. But this would give equal weightage to each rank.
                        # Consider the scenario where one rank has 100 valid tokens but the other has 300 valid tokens: with this alternate strategy, both ranks' losses would get equal weightage.
                        # Therefore the current strategy, which sums all ranks' loss and divide by the total valid tokens, is better.

                        # Dividing my accum_steps is not required, as the above loss is divided by n_valid, which is the number of valid tokens in the whole batch (not one micro batch)
                        # Note that n_valid is calculated before this for loop

                        # Remember that losses are only being accumulated in this loop. The gradients are propagated backwards when optimizer.step() runs.

                        loss.backward()
                        # On all but the last accumulation step, this computes the gradients of the loss wrt all model params that have requires_grad=True
                        # When contextlib.nullcontext() is used (i.e., the last accumulation step), it runs DDP's own all-reduce, which AVERAGES the gradients for every parameter (across ranks)

                    with torch.no_grad():
                        rs = row_sums.detach()
                        rt = target_mask.sum(dim=1).float()     # Since target_mask has the shape (B, context_length), summing over dim=1 gives the number of valid loss-tokens in each row. 
                        # Therefore, rt has the shape (B,)

                        rep = mask.all(dim=1).float()          # replay rows have mask==1 everywhere; SFT rows never do. This is because every token counts towards the row's loss in replay rows.
                        # mask.all(dim=1) returns (B,) booleans. float() converts the booleans to 1.0 or 0.0.

                        stats += torch.stack([(rs * (1 - rep)).sum(),   # sft_loss (in this microbatch)
                                              (rt * (1 - rep)).sum(),   # sft_tokens (in this microbatch)
                                              (rs * rep).sum(),         # replay loss ...
                                              (rt * rep).sum()])        # replay tokens ...

                lr = get_lr_wsd(global_step, max_steps, args.lr, args.warmup_steps,
                                args.decay_steps, args.min_lr_ratio, args.decay_style)
                for g in optimizer.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)                    # Getting the learning rate multiplier for each parameter group
                
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)        # This clips the already averaged gradients; it doesn't require cross-rank communication
                optimizer.step()            # Important: optimizer.step() doesn't require cross-rank communication at all

                # Same placement as pretraining: after step (post-clip grads), before zero_grad
                if global_rank == 0 and global_step % args.param_log_freq_steps == 0:
                    log_param_and_grad_stats(raw_model, global_step,
                                             log_histograms=(global_step % args.param_hist_freq_steps == 0))

                optimizer.zero_grad()
                global_step += 1            # In the pretraining script, this comes under 'if not is_accumulating'. That is not necessary here as the accumulation is done within the above for loop.
                step_in_epoch += 1
                tokens_consumed += tokens_per_step      # tokens_per_step is calculated over all accumulation_steps, not just the optimizer step

                log_now = (global_step % 10 == 0)
                if log_now:                 # Logging every 10 steps
                    dist.all_reduce(stats)       # same condition on every rank

                torch.cuda.synchronize(device)          # The cuda sync is required here. Without it, step_s would only measure how long the CPU takes to queue the above operations
                # The sync blocks the CPU until all ranks have finished the above steps. Side note: the CPU cannot keep queueing kernels and run ahead. The queue has limited room.
                # Something very similar is happening in the pretraining script, as it has a sync() after torch.cuda.Event(enable_timing=True)...record() and before the gpu_compute_s calculation
                # Important: note that the dist.all_reduce forces the GPUs to sync, but doesn't result in a CPU-GPU sync

                step_s = time.perf_counter() - step_start

                if global_rank == 0:
                    rolling_step_times.append(step_s)
                    rolling_token_counts.append(tokens_per_step)
                    if len(rolling_step_times) > args.throughput_window_steps:          # Helps to limit the rolling window to the specified number of elements
                        rolling_step_times.pop(0)
                        rolling_token_counts.pop(0)
                    rolling_tps = sum(rolling_token_counts) / max(sum(rolling_step_times), 1e-9)        # tokens per second

                    log_dict = {}
                    if log_now:
                        s = stats.tolist()
                        log_dict.update({
                            "train/loss": (s[0] + s[2]) / max(s[1] + s[3], 1.0),        # (sft_loss + replay_loss) / (sft_tokens + replay_tokens)
                            "train/lr": lr,
                            "train/grad_norm": grad_norm.item(),
                            "train/tokens_consumed": tokens_consumed,
                            "train/loss_target_tokens": s[1] + s[3],
                            "train/epoch": epoch + step_in_epoch / steps_per_epoch,
                            "global_step": global_step,
                        })
                        if s[1] > 0:
                            log_dict["train/sft_loss"] = s[0] / s[1]
                        if s[3] > 0:
                            log_dict["train/replay_loss"] = s[2] / s[3]
                    
                    if global_step % args.perf_log_freq_steps == 0:
                        logging.info(f"[Perf] step={global_step} ({step_in_epoch}/{steps_per_epoch} of epoch {epoch + 1}) "
                                     f"wall={step_s:.3f}s dataloader_wait={dataloader_wait_s:.3f}s "
                                     f"tok/s={tokens_per_step / max(step_s, 1e-9):.0f} rolling_tok/s={rolling_tps:.0f}")
                        log_dict.update({
                            "perf/step_time_s": step_s,
                            "perf/dataloader_wait_s": dataloader_wait_s,
                            "perf/tokens_per_sec": tokens_per_step / max(step_s, 1e-9),
                            "perf/rolling_tokens_per_sec": rolling_tps,
                            "global_step": global_step,
                        })
                    if log_dict:
                        wandb.log(log_dict)

                # ---- evaluation (all ranks) ----
                is_epoch_end = (step_in_epoch == steps_per_epoch)
                is_final = (global_step == max_steps)
                if (global_step % args.eval_freq_steps == 0) or is_epoch_end or is_final:
                    run_eval(raw_model, eval_sets, tokenizer, device, args, global_rank, world_size,
                             global_step, epoch)

                # ---- async checkpoint: every N steps counted from the start of the epoch, at each epoch end, and at the end ----
                is_periodic = args.save_freq_steps > 0 and (step_in_epoch % args.save_freq_steps == 0)
                if global_rank == 0 and (is_periodic or is_epoch_end or is_final):
                    kind = "final" if is_final else ("epoch_end" if is_epoch_end else "periodic")
                    save_ckpt(kind, epoch, step_in_epoch)

    except Exception as e:
        logging.error(f"An error occurred while performing distributed model training:\n{e}")
        traceback.print_exc()
        raise e


# ================

def parse_args():
    parser = argparse.ArgumentParser(description="SLM instruction fine-tuning on RunPod")

    # Paths
    parser.add_argument("--sft_data_dir", type=str, required=True,
                        help="Output directory of prepare_sft_data.py (train_/test_/replay_val_ *.npy)")
    parser.add_argument("--pretrained_model_path", type=str, default=None,
                        help="Pretrained checkpoint (.pt with 'model_state_dict', or a raw state dict). Used only when "
                             "there is no SFT checkpoint to resume from.")
    parser.add_argument("--save_model_to_path", type=str, default="/workspace/sft_checkpoints",
                        help="Where SFT checkpoints are written / auto-resumed from. Keep separate from the pretraining dir.")
    parser.add_argument("--resume_from", type=str, default=None, help="Explicit SFT checkpoint to resume from")
    parser.add_argument("--tokenizer_path", type=str, default="/workspace/tokenizer_cache/cosmo2-tokenizer")

    # Model / batch
    parser.add_argument("--context_length", type=int, default=1152,
                        help="Must equal the pretrained model's context length (and the one used in prepare_sft_data.py)")
    parser.add_argument("--drop_rate", type=float, default=0.1, help="Dropout (pretraining used 0.1)")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU batch size (rows)")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--num_gpu_workers", type=int, default=4, help="DataLoader workers per rank")
    parser.add_argument("--seed", type=int, default=123)

    # Length of training
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Override total optimizer steps (default: num_epochs * steps_per_epoch)")

    # Optimization
    parser.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--embedding_lr_mult", type=float, default=1.0, help="LR multiplier for tok_emb (1.0 = same LR)")
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--decay_steps", type=int, default=-1,
                        help="Length of the final decay window; -1 = decay over all steps after warmup")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="Final LR as a fraction of peak LR")
    parser.add_argument("--decay_style", type=str, default="cosine", choices=["linear", "cosine"])

    # Eval / checkpoints
    parser.add_argument("--eval_freq_steps", type=int, default=250, help="Evaluate every N steps (also at each epoch end and at the end)")
    parser.add_argument("--eval_num_batches", type=int, default=100,
                        help="Eval batches per GPU per eval set; -1 = the entire eval split")
    parser.add_argument("--skip_eval_at_start", action="store_true", help="Skip the step-0 baseline evaluation")
    parser.add_argument("--save_freq_steps", type=int, default=500,
                        help="Save a checkpoint every N steps counted from the start of each epoch "
                             "(plus at every epoch end and at the end of training)")

    # Logging
    parser.add_argument("--wandb_project", type=str, default="SLM-SFT")
    parser.add_argument("--param_log_freq_steps", type=int, default=100,
                        help="Log per-layer param/grad scalar stats (mean/std/abs_max/norm) every N steps")
    parser.add_argument("--param_hist_freq_steps", type=int, default=1000,
                        help="Log full param/grad histograms every N steps")
    parser.add_argument("--throughput_window_steps", type=int, default=50)
    parser.add_argument("--perf_log_freq_steps", type=int, default=10)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 5. Main Entrypoint & Initialization
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.info("Initializing fine-tuning environment")
    args = parse_args()
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    # The following line is also in the pretraining script. It is essentially enabling mixed
    torch.set_float32_matmul_precision("high")          # The max precision is "highest", which uses full fp32. "high" uses TF32 (TensorFloat-32) or a BF16x3 trick, depending on the hardware.

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)       # Important to run this before any dist.all_reduce or other collective operations, so that each rank points at its own GPU and all ranks don't create a CUDA context on GPU 0
    device = torch.device(f"cuda:{local_rank}")

    # Must match the pretrained model exactly (except drop_rate, which has no parameters)
    GPT_CONFIG = {
        "vocab_size": 50304,
        "context_length": args.context_length,
        "emb_dim": 1152,
        "n_heads": 18,
        "n_kv_heads": 6,
        "n_layers": 24,
        "drop_rate": args.drop_rate,
        "qkv_bias": False
    }

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)

    # ---- data ----
    d = args.sft_data_dir
    train_ds = PackedRows(os.path.join(d, "train_tokens.npy"), os.path.join(d, "train_mask.npy"))

    if train_ds.tokens.shape[1] != args.context_length + 1:
        raise ValueError(f"Data rows have {train_ds.tokens.shape[1]} tokens but --context_length {args.context_length} "
                         f"needs {args.context_length + 1}. Re-run prepare_sft_data.py with the same context length.")
    
    eval_sets = {"test": (np.load(os.path.join(d, "test_tokens.npy"), mmap_mode="r"),
                          np.load(os.path.join(d, "test_mask.npy"), mmap_mode="r"))}        # mmap_mode = 'r' means the arrays aren't loaded into RAM. Any row can be read in O(1) from disk.
    
    if os.path.exists(os.path.join(d, "replay_val_tokens.npy")):
        eval_sets["replay_val"] = (np.load(os.path.join(d, "replay_val_tokens.npy"), mmap_mode="r"),
                                   np.load(os.path.join(d, "replay_val_mask.npy"), mmap_mode="r"))

    global_batch_rows = args.batch_size * args.accumulation_steps * world_size
    steps_per_epoch = len(train_ds) // global_batch_rows
    if steps_per_epoch == 0:
        raise ValueError("Fewer training rows than one global batch.")
    max_steps = args.max_steps if args.max_steps > 0 else args.num_epochs * steps_per_epoch
    if args.decay_steps < 0:
        args.decay_steps = max_steps

    if global_rank == 0:
        logging.info(f"Train rows={len(train_ds)} | global batch={global_batch_rows} rows "
                     f"({global_batch_rows * args.context_length} tokens) | steps/epoch={steps_per_epoch} "
                     f"| max_steps={max_steps} ({max_steps / steps_per_epoch:.2f} epochs)")
        wandb.init(project=args.wandb_project,
                   config={**GPT_CONFIG, **vars(args), "steps_per_epoch": steps_per_epoch, "max_steps_total": max_steps,
                           "train_rows": len(train_ds), "world_size": world_size})

    # ---- model: pretrained weights (fresh start) or full SFT checkpoint (resume) ----
    raw_model = GPTModel(GPT_CONFIG).to(device)

    start_step, tokens_consumed_init, optimizer_state = 0, 0, None

    resume_path = resolve_resume_path(args) if global_rank == 0 else None
    holder = [resume_path]
    dist.broadcast_object_list(holder, src=0)       # dist.broadcast_object_list sends picklable Python objects (strings, None, dicts, …) from one rank to all the others. 
    # Here it is sending 'holder' from rank 0 to the other ranks. The pretraining script has this line too.
    resume_path = holder[0]

    if resume_path:
        logging.info(f"Resuming SFT from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")      # torch.load normally loads each tensor back on the device it was saved from. Without map_location, 
        # every rank would load the whole checkpoint onto GPU 0. Even if they don't lead to an OOM error, they create a CUDA context on GPU 0 and use memory for the rest of the run.
        # Instead, they're loaded to the CPU first (each rank loads one copy to the CPU RAM) and then loaded to GPUs in the next line.

        raw_model.load_state_dict(_clean_keys(ckpt["model_state_dict"]))
        start_step = ckpt["global_step"]
        tokens_consumed_init = ckpt.get("tokens_consumed", 0)
        optimizer_state = ckpt["optimizer_state_dict"]
        if ckpt.get("global_batch_rows", global_batch_rows) != global_batch_rows or \
           ckpt.get("steps_per_epoch", steps_per_epoch) != steps_per_epoch:
            logging.warning("Batch geometry (GPUs x batch_size x accumulation) or the dataset differs from the checkpoint's "
                            "run: the data position after resuming will only be approximate.")
        del ckpt
    else:
        if not args.pretrained_model_path:
            raise ValueError("No SFT checkpoint to resume from, so --pretrained_model_path is required.")
        logging.info(f"Loading pretrained weights from {args.pretrained_model_path}")
        ckpt = torch.load(args.pretrained_model_path, map_location="cpu")
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        raw_model.load_state_dict(_clean_keys(sd), strict=True)
        del ckpt, sd
        logging.info("Loaded pretrained weights (fresh optimizer state).")

    optimizer = build_optimizer(raw_model, args.lr, args.weight_decay, args.embedding_lr_mult)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    model = torch.compile(raw_model)
    model = DDP(model, device_ids=[local_rank])
    ## Compiling traces the model's code to a graph and generates optimized GPU kernels for that graph.
    # It leads to fewer kernels (which means fewer data reads and writes to GPU memory). This also means the \
    # CPU spends less time launching kernels. Compiling leads to speedups of 1.3-2x in transformer training.
    
    # (wandb.watch() intentionally not used --  its hooks are unreliable on a torch.compile'd + DDP-wrapped model

    try:
        logging.info("Starting fine-tuning")
        train_sft(model=model, raw_model=raw_model, train_ds=train_ds, eval_sets=eval_sets, optimizer=optimizer,
                  device=device, tokenizer=tokenizer, args=args, global_rank=global_rank, world_size=world_size,
                  date_today=date.today(), start_step=start_step, tokens_consumed_init=tokens_consumed_init,
                  steps_per_epoch=steps_per_epoch, max_steps=max_steps)
        logging.info("Fine-tuning finished")

    except Exception as e:
        logging.error(f"Error encountered in training execution: \n{e}")
        traceback.print_exc()
        raise e

    finally:
        if global_rank == 0 and checkpoint_threads:
            logging.info(f"Waiting on {len(checkpoint_threads)} pending checkpoint write(s)...")
            for t in checkpoint_threads:
                t.join(timeout=600)
                if t.is_alive():
                    logging.error("A checkpoint write thread did not finish in time -- may be lost.")

        # All ranks wait for rank 0's checkpoint threads before tearing down NCCL (see the pretraining script's note).
        # Without this, ranks 1..N reach destroy_process_group() immediately, tear down, and exit 
        # -- so by the time rank 0 gets there, its peers are already gone and it hangs waiting for a
        # collective response nobody's left to send, until its own NCCL watchdog times out
        dist.barrier()

        dist.destroy_process_group()
        if global_rank == 0:
            wandb.finish()
