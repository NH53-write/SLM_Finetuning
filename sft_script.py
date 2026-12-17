"""
Instruction fine-tuning for the 400M SLM (adapted from the pretraining script).

Data comes from prepare_sft_data.py: fixed-length packed rows (context_length + 1 tokens) plus a 0/1 loss mask.
SFT rows have the mask on assistant tokens only; replay rows have the mask on everywhere,
so one masked cross-entropy handles both kinds of data.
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
# Dynamo crashes on gradient checkpointing under DDP optimization; let standard DDP handle gradient syncing.

logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Helpers from the pretraining script
# ---------------------------------------------------------------------------

checkpoint_threads = []

def save_checkpoint_async_local(state_dict, checkpoint_dir, relative_path):
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)

    destination_path = os.path.join(checkpoint_dir, relative_path)

    def write_to_disk():
        try:
            os.makedirs(os.path.dirname(destination_path), exist_ok=True)

            buffer.seek(0)

            # Write to a temp file, then atomically rename
            tmp_path = destination_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(buffer.read())
            os.replace(tmp_path, destination_path)

            logging.info(f"\n[Async Saver] Successfully wrote checkpoint to {destination_path}")

        except Exception as e:
            logging.error(f"\n[Async Saver] Error saving checkpoint to {destination_path}: {e}")

    thread = threading.Thread(target=write_to_disk)
    thread.start()
    checkpoint_threads.append(thread)


_CHECKPOINT_STEP_PATTERN = re.compile(r"model_step_(\d+)\.pt$")

def find_latest_checkpoint(checkpoint_dir):
    """Returns the highest-step checkpoint across all checkpoints_<date> folders, or None."""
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
    """e.g. "trf_blocks.5.att.W_query.weight" -> ("layer5", "attention")"""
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
    """
    Logs per-layer, per-component param and grad stats to wandb.
    Call after backward() and before zero_grad(), on rank 0 only.
    """
    groups = {}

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
        log_dict[f"{kind}/{prefix}/norm"] = g["sumsq"].sqrt().item()

    wandb.log(log_dict)


def get_lr_wsd(step, max_steps, peak_lr, warmup_steps, decay_steps, min_lr_ratio=0.1, decay_style="linear"):
    """Warmup-Stable-Decay learning rate."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = max(warmup_steps, max_steps - decay_steps)

    if step < decay_start:
        return peak_lr

    progress = (step - decay_start) / max(1, max_steps - decay_start)
    progress = min(progress, 1.0)
    min_lr = peak_lr * min_lr_ratio

    if decay_style == "cosine":
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak_lr - min_lr) * cosine_factor
    else:  # linear
        return peak_lr - (peak_lr - min_lr) * progress


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
class PackedRows(Dataset):
    """Rows of (context_length + 1) tokens plus a 0/1 loss mask, memory-mapped from prepare_sft_data.py output."""

    def __init__(self, tokens_path, mask_path):
        self.tokens = np.load(tokens_path, mmap_mode="r")
        self.mask = np.load(mask_path, mmap_mode="r")
        assert self.tokens.shape == self.mask.shape, "tokens/mask shape mismatch"

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, i):
        return (torch.from_numpy(self.tokens[i].astype(np.int64)),
                torch.from_numpy(self.mask[i].astype(np.bool_)))


def make_epoch_batches(n_rows, epoch, seed, batch_size, accum, world_size, rank,
                       steps_per_epoch, start_step_in_epoch):
    """
    Deterministic shuffle for `epoch`. Returns this rank's micro-batches (lists of row indices)
    from `start_step_in_epoch` onward, so resuming mid-epoch is just an index slice.
    """
    g = batch_size * accum * world_size
    perm = np.random.default_rng(seed + epoch).permutation(n_rows)[: steps_per_epoch * g]
    perm = perm.reshape(steps_per_epoch, accum, world_size, batch_size)[start_step_in_epoch:, :, rank, :]
    return [mb.tolist() for step in perm for mb in step]


def make_epoch_loader(ds, batches, num_workers):
    return DataLoader(ds, batch_sampler=batches, num_workers=num_workers, pin_memory=True,
                      prefetch_factor=8 if num_workers > 0 else None)


# ---------------------------------------------------------------------------
# 2. Loss and evaluation
# ---------------------------------------------------------------------------
def masked_token_losses(input_batch, target_batch, target_mask, model):
    """Per-token cross-entropy, 0 where target_mask is False. Returns a (B, T) tensor."""
    targets = target_batch.masked_fill(~target_mask, -100)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_batch)
        loss_tok = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="none"
        )
    return loss_tok.view(targets.shape)


@torch.no_grad()
def evaluate_rows(raw_model, tokens_arr, mask_arr, device, batch_size, num_batches, rank, world_size):
    """
    Mean loss per target token. Rows are sharded across ranks and the sums are all-reduced,
    so every rank must call this.
    """
    raw_model.eval()
    idx = np.arange(rank, tokens_arr.shape[0], world_size)

    if num_batches > 0:
        idx = idx[: num_batches * batch_size]

    loss_sum = torch.zeros((), device=device)
    tok_sum = torch.zeros((), device=device)

    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]

        tokens = torch.from_numpy(tokens_arr[b].astype(np.int64)).to(device)
        mask = torch.from_numpy(mask_arr[b].astype(np.bool_)).to(device)

        loss_tok = masked_token_losses(tokens[:, :-1], tokens[:, 1:], mask[:, 1:], raw_model)

        loss_sum += loss_tok.sum()
        tok_sum += mask[:, 1:].sum()

    stats = torch.stack([loss_sum, tok_sum])
    dist.all_reduce(stats)
    raw_model.train()

    return (stats[0] / stats[1].clamp(min=1)).item()


def build_chat_prompt_ids(tok, user_text):
    """Same pieces/BPE boundaries as prepare_sft_data.make_encoder, ending right after 'assistant\\n'."""
    im_start, im_end = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    return [im_start] + enc("user\n") + enc(user_text) + [im_end] + enc("\n") + [im_start] + enc("assistant\n")


@torch.no_grad()
def generate_chat_sample(raw_model, tok, device, user_text, context_length, max_new_tokens=150, temperature=0.8):
    """Samples a reply. Returns (text, stopped) where `stopped` is True if the model emitted <|endoftext|>."""
    raw_model.eval()
    stop_ids = set(tok.convert_tokens_to_ids(["<|endoftext|>"]))
    ids = torch.tensor(build_chat_prompt_ids(tok, user_text), device=device).unsqueeze(0)
    prompt_len = ids.shape[1]
    stopped = False

    for _ in range(max_new_tokens):
        if ids.shape[1] >= context_length:
            break
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = raw_model(ids)
        probs = torch.softmax(logits[:, -1, :].float() / temperature, dim=-1)

        next_token = torch.multinomial(probs, num_samples=1)
        ids = torch.cat((ids, next_token), dim=1)
        if next_token.item() in stop_ids:
            stopped = True
            break
    raw_model.train()
    return tok.decode(ids[0, prompt_len:].tolist(), skip_special_tokens=False), stopped


EVAL_PROMPTS = [
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
    "Write a short email asking my manager for a day off next Friday.",
    "Give me three tips for studying effectively.",
]


def run_eval(raw_model, eval_sets, tokenizer, device, args, global_rank, world_size, global_step, epoch):
    """Called on all ranks (collectives inside evaluate_rows); only rank 0 generates samples and logs."""
    metrics = {}
    t_tokens, t_mask = eval_sets["test"]
    metrics["eval/val_loss"] = evaluate_rows(raw_model, t_tokens, t_mask, device, args.batch_size,
                                             args.eval_num_batches, global_rank, world_size)
    metrics["eval/val_perplexity"] = math.exp(min(metrics["eval/val_loss"], 50))

    if "replay_val" in eval_sets:               # forgetting monitor
        r_tokens, r_mask = eval_sets["replay_val"]
        metrics["eval/pretrain_val_loss"] = evaluate_rows(raw_model, r_tokens, r_mask, device, args.batch_size,
                                                          args.eval_num_batches, global_rank, world_size)

    if global_rank == 0:
        table_data, n_stopped = [], 0

        for prompt in EVAL_PROMPTS:
            text, stopped = generate_chat_sample(raw_model, tokenizer, device, prompt, args.context_length)
            n_stopped += int(stopped)
            table_data.append([global_step, prompt, text, stopped])

        metrics["eval/stop_rate"] = n_stopped / len(EVAL_PROMPTS)
        metrics["eval/samples"] = wandb.Table(
            columns=["Global Step", "Prompt", "Generated Output", "Stopped"], data=table_data)
        metrics["global_step"] = global_step
        metrics["epoch"] = epoch
        wandb.log(metrics)
        logging.info(f"[Eval] step={global_step} " +
                     " ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in metrics.items() if isinstance(v, float) and k.startswith("eval/")))


# ---------------------------------------------------------------------------
# 3. Checkpoint / resume helpers
# ---------------------------------------------------------------------------
def resolve_resume_path(args):
    """--resume_from wins; otherwise the latest checkpoint in --save_model_to_path; otherwise None."""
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
    """AdamW with no weight decay on norms/biases and an optional LR multiplier for the (tied) token embedding."""
    decay, no_decay, emb = [], [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if "tok_emb" in name:
            emb.append(p)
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
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }


# ---------------------------------------------------------------------------
# 4. Training loop
# ---------------------------------------------------------------------------
def train_sft(model, raw_model, train_ds, eval_sets, optimizer, device, tokenizer, args, global_rank,
              world_size, date_today, start_step, tokens_consumed_init, steps_per_epoch, max_steps):
    model.train()
    A, B = args.accumulation_steps, args.batch_size
    context_length = args.context_length
    global_batch_rows = B * A * world_size
    tokens_per_step = B * context_length * world_size * A
    train_rows = len(train_ds)

    global_step = start_step
    tokens_consumed = tokens_consumed_init
    saved_steps = set()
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

    if not args.skip_eval_at_start and start_step == 0:
        run_eval(raw_model, eval_sets, tokenizer, device, args, global_rank, world_size, 0, 0)

    try:
        while global_step < max_steps:
            epoch = global_step // steps_per_epoch
            step_in_epoch = global_step % steps_per_epoch
            if global_rank == 0:
                logging.info(f"=== Epoch {epoch + 1} | resuming at step_in_epoch={step_in_epoch}/{steps_per_epoch} ===")

            batches = make_epoch_batches(train_rows, epoch, args.seed, B, A, world_size, global_rank,
                                         steps_per_epoch, step_in_epoch)
            loader_iter = iter(make_epoch_loader(train_ds, batches, args.num_gpu_workers))

            while step_in_epoch < steps_per_epoch and global_step < max_steps:
                step_start = time.perf_counter()
                wait_start = time.perf_counter()

                micro = []
                for _ in range(A):
                    tokens, mask = next(loader_iter)
                    micro.append((tokens.to(device, non_blocking=True), mask.to(device, non_blocking=True)))
                dataloader_wait_s = time.perf_counter() - wait_start

                # Total loss-target tokens across the whole global batch
                n_valid = sum(m[:, 1:].sum() for _, m in micro).float()
                dist.all_reduce(n_valid)

                # [sft_loss_sum, sft_tokens, replay_loss_sum, replay_tokens]
                stats = torch.zeros(4, device=device)

                for j, (tokens, mask) in enumerate(micro):
                    input_batch, target_batch, target_mask = tokens[:, :-1], tokens[:, 1:], mask[:, 1:]

                    with model.no_sync() if j < A - 1 else contextlib.nullcontext():
                        loss_tok = masked_token_losses(input_batch, target_batch, target_mask, model)
                        row_sums = loss_tok.sum(dim=1)

                        # Normalize by global target-token count; * world_size undoes DDP's gradient averaging
                        loss = row_sums.sum() * world_size / n_valid

                        loss.backward()

                    with torch.no_grad():
                        rs = row_sums.detach()
                        rt = target_mask.sum(dim=1).float()

                        rep = mask.all(dim=1).float()          # replay rows have mask==1 everywhere

                        stats += torch.stack([(rs * (1 - rep)).sum(),
                                              (rt * (1 - rep)).sum(),
                                              (rs * rep).sum(),
                                              (rt * rep).sum()])

                lr = get_lr_wsd(global_step, max_steps, args.lr, args.warmup_steps,
                                args.decay_steps, args.min_lr_ratio, args.decay_style)
                for g in optimizer.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                if global_rank == 0 and global_step % args.param_log_freq_steps == 0:
                    log_param_and_grad_stats(raw_model, global_step,
                                             log_histograms=(global_step % args.param_hist_freq_steps == 0))

                optimizer.zero_grad()
                global_step += 1
                step_in_epoch += 1
                tokens_consumed += tokens_per_step

                log_now = (global_step % 10 == 0)
                if log_now:
                    dist.all_reduce(stats)

                torch.cuda.synchronize(device)

                step_s = time.perf_counter() - step_start

                if global_rank == 0:
                    rolling_step_times.append(step_s)
                    rolling_token_counts.append(tokens_per_step)
                    if len(rolling_step_times) > args.throughput_window_steps:
                        rolling_step_times.pop(0)
                        rolling_token_counts.pop(0)
                    rolling_tps = sum(rolling_token_counts) / max(sum(rolling_step_times), 1e-9)

                    log_dict = {}
                    if log_now:
                        s = stats.tolist()
                        log_dict.update({
                            "train/loss": (s[0] + s[2]) / max(s[1] + s[3], 1.0),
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

                # ---- async checkpoint ----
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
# 5. Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.info("Initializing fine-tuning environment")
    args = parse_args()
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    torch.set_float32_matmul_precision("high")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Must match the pretrained model exactly (except drop_rate)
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
                          np.load(os.path.join(d, "test_mask.npy"), mmap_mode="r"))}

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
    dist.broadcast_object_list(holder, src=0)
    resume_path = holder[0]

    if resume_path:
        logging.info(f"Resuming SFT from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")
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

        # All ranks wait for rank 0's checkpoint threads before tearing down NCCL
        dist.barrier()

        dist.destroy_process_group()
        if global_rank == 0:
            wandb.finish()
