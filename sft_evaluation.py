"""
Compare the pretrained model with the instruction-fine-tuned model on the same data.

  1. LOSS        packed rows from prepare_sft_data.py (test + replay_val), whole split.
                 Reported separately for: all loss-target tokens, assistant *content* tokens (stop tokens excluded),
                 and the <|im_end|> / <|endoftext|> stop tokens alone (how well each model predicts "the answer ends here").
  2. GENERATION  replies (greedy by default, or sampled with --gen_temperature) to held-out test prompts: stop rate, reply length, repetition, role-token leakage.
                 Every reply is saved to generations.jsonl so you can read them / run a judge on them later.
  3. BENCHMARKS  zero-shot multiple choice (HellaSwag, ARC-Easy, ARC-Challenge) scored by log-likelihood, to check
                 that fine-tuning did not wreck general knowledge.

Does greedy decoding by default. Modify gen_temperature to change sampling.
                 
"""
import os
import re
import sys
import json
import math
import glob
import random
import argparse
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)

import torch
import torch.nn.functional as F
from tqdm import tqdm

# Must match the trained model (same as sft_script.py); drop_rate is irrelevant at eval time.
def make_gpt_config(context_length):
    return {
        "vocab_size": 50304,
        "context_length": context_length,
        "emb_dim": 1152,
        "n_heads": 18,
        "n_kv_heads": 6,
        "n_layers": 24,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }


HANDWRITTEN_PROMPTS = [
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
    "Write a short email asking my manager for a day off next Friday.",
    "Give me three tips for studying effectively.",
    "What is the difference between weather and climate?",
    "Rewrite this sentence to sound more formal: hey, can u send me the report asap?",
]


# ---------------------------------------------------------------------------
# Checkpoints / model loading
# ---------------------------------------------------------------------------
def resolve_checkpoint(path):
    """A .pt file is used as is; for a directory, the checkpoint with the highest step number (searches subfolders)."""
    if os.path.isfile(path):
        return path
    cands = []
    for f in glob.glob(os.path.join(path, "**", "model_step_*.pt"), recursive=True):
        m = re.search(r"model_step_(\d+)", os.path.basename(f))
        if m:
            cands.append((int(m.group(1)), "final" in os.path.basename(f), f))
    if not cands:
        raise FileNotFoundError(f"No model_step_*.pt checkpoint found under {path}")
    return max(cands)[2]


def _clean_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        out[k.replace("_orig_mod.", "")] = v
    return out


def load_model(ckpt_path, context_length, device):
    from model_objects import GPTModel          # imported here so the helpers above are usable without the model code
    model = GPTModel(make_gpt_config(context_length))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    info = {"global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None}
    model.load_state_dict(_clean_keys(sd), strict=True)
    del ckpt, sd
    return model.to(device).eval(), info


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. Loss on packed rows
# ---------------------------------------------------------------------------
def _safe_div(a, b):
    return a / b if b > 0 else float("nan")


@torch.no_grad()
def eval_loss(model, tokens_arr, mask_arr, device, batch_size, limit, im_end, eot):
    n = tokens_arr.shape[0] if limit is None else min(limit, tokens_arr.shape[0])
    names = ("all", "content", "im_end", "eot")
    loss_sum = {k: 0.0 for k in names}
    count = {k: 0 for k in names}
    prob_sum = 0.0
    for s in tqdm(range(0, n, batch_size), desc="  loss", leave=False):
        e = min(s + batch_size, n)
        t = torch.from_numpy(tokens_arr[s:e].astype(np.int64)).to(device)
        m = torch.from_numpy(mask_arr[s:e].astype(np.bool_)).to(device)
        x, y, my = t[:, :-1], t[:, 1:], m[:, 1:]
        with autocast(device):
            logits = model(x)
        nll = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").view(y.shape)
        sels = {
            "all": my,
            "content": my & (y != im_end) & (y != eot),     # assistant text only, stop tokens excluded
            "im_end": my & (y == im_end),
            "eot": my & (y == eot),
        }
        for k, sel in sels.items():
            loss_sum[k] += nll[sel].sum().item()
            count[k] += int(sel.sum().item())
        prob_sum += torch.exp(-nll[sels["im_end"]]).sum().item()

    res = {"rows": n, "target_tokens": count["all"]}
    for k in names:
        res[f"nll_{k}"] = _safe_div(loss_sum[k], count[k])
        res[f"n_{k}"] = count[k]
    for k in ("all", "content"):
        res[f"ppl_{k}"] = math.exp(min(res[f"nll_{k}"], 50)) if count[k] else float("nan")
    res["p_im_end"] = _safe_div(prob_sum, count["im_end"])    # mean probability given to the true <|im_end|>
    return res


# ---------------------------------------------------------------------------
# 2. Generation
# ---------------------------------------------------------------------------
def chat_prompt_ids(tok, user_text, im_start, im_end):
    """Same layout as training: <|im_start|>user\\n{q}<|im_end|>\\n<|im_start|>assistant\\n"""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    return [im_start] + enc("user\n") + enc(user_text) + [im_end] + enc("\n") + [im_start] + enc("assistant\n")


def build_prompts(args, tok):
    """Hand-written prompts + the first user turn of randomly chosen held-out test conversations."""
    prompts = [{"source": "handwritten", "prompt": p, "reference": None} for p in HANDWRITTEN_PROMPTS]
    if args.sft_dataset_path and os.path.exists(args.sft_dataset_path):
        from datasets import load_from_disk
        test = load_from_disk(args.sft_dataset_path)["test"]
        order = list(range(len(test)))
        random.Random(args.seed).shuffle(order)
        picked = 0
        for i in order:
            if picked >= args.gen_num_prompts:
                break
            msgs = test[i]["messages"]
            user = next((m["content"] for m in msgs if m["role"] == "user"), None)
            asst = next((m["content"] for m in msgs if m["role"] == "assistant"), None)
            if not user or not asst:
                continue
            if len(tok(user, add_special_tokens=False)["input_ids"]) > args.gen_max_prompt_tokens:
                continue
            prompts.append({"source": f"test[{i}]", "prompt": user, "reference": asst})
            picked += 1
    else:
        logging.warning("--sft_dataset_path not found: generation uses only the hand-written prompts.")
    return prompts


def pick_next_token(logits, temperature, top_p, generator, vocab_limit=None):
    """Greedy when temperature <= 0; otherwise temperature sampling with optional nucleus (top-p) filtering.
    vocab_limit drops the padded embedding rows that have no real token (50304 vs the tokenizer's 49152)."""
    if vocab_limit is not None:
        logits = logits[:vocab_limit]
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_p, dim=-1) - sorted_p       # probability mass ranked above each token
        sorted_p = sorted_p.masked_fill(before > top_p, 0.0)      # keep the smallest set reaching top_p (top token always kept)
        choice = torch.multinomial(sorted_p / sorted_p.sum(), 1, generator=generator)
        return int(sorted_idx[choice])
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate(model, prompt_ids, stop_ids, max_new_tokens, context_length, device,
             temperature=0.0, top_p=1.0, generator=None, vocab_limit=None):
    ids = torch.tensor([prompt_ids], device=device)
    new, stopped = [], False
    for _ in range(max_new_tokens):
        if ids.shape[1] >= context_length:
            break
        with autocast(device):
            logits = model(ids)
        nxt = pick_next_token(logits[0, -1], temperature, top_p, generator, vocab_limit)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        new.append(nxt)
        if nxt in stop_ids:
            stopped = True
            break
    return new, stopped


def repeated_ngram_frac(tokens, n=4):
    """Fraction of n-grams that are repeats of an earlier n-gram: ~0 for varied text, near 1 for a loop."""
    if len(tokens) < n + 1:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def run_generation(model, tok, prompts, args, device, special):
    im_start, im_end, eot = special
    stop_ids = {im_end, eot}
    records = []
    gen = torch.Generator(device=device) if args.gen_temperature > 0 else None
    for i, p in enumerate(tqdm(prompts, desc="  generate", leave=False)):
        if gen is not None:
            gen.manual_seed(args.gen_seed + i)       # prompt i always gets the same random stream, so reruns reproduce exactly
        prompt_ids = chat_prompt_ids(tok, p["prompt"], im_start, im_end)
        new, stopped = generate(model, prompt_ids, stop_ids, args.gen_max_new_tokens, args.context_length, device,
                                temperature=args.gen_temperature, top_p=args.gen_top_p, generator=gen,
                                vocab_limit=len(tok))
        body = new[:-1] if stopped else new
        records.append({
            "text": tok.decode(new, skip_special_tokens=False),
            "new_tokens": len(new),
            "stopped": stopped,
            "hit_max": (not stopped) and len(new) >= args.gen_max_new_tokens,
            "rep4": repeated_ngram_frac(body),
            "leaked_im_start": im_start in new,       # started a new turn on its own instead of stopping
        })
    n = len(records)
    lens = sorted(r["new_tokens"] for r in records)
    summary = {
        "decoding": {"temperature": args.gen_temperature, "top_p": args.gen_top_p, "seed": args.gen_seed,
                     "max_new_tokens": args.gen_max_new_tokens},
        "n_prompts": n,
        "stop_rate": sum(r["stopped"] for r in records) / n,
        "hit_max_rate": sum(r["hit_max"] for r in records) / n,
        "mean_new_tokens": sum(lens) / n,
        "median_new_tokens": lens[n // 2],
        "mean_rep4": sum(r["rep4"] for r in records) / n,
        "looping_rate": sum(r["rep4"] > 0.3 for r in records) / n,
        "leak_im_start_rate": sum(r["leaked_im_start"] for r in records) / n,
    }
    return summary, records


# ---------------------------------------------------------------------------
# 3. Zero-shot multiple-choice benchmarks (log-likelihood scoring)
# ---------------------------------------------------------------------------
def hs_preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


_NUM2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def arc_gold(labels, answer_key):
    norm = lambda s: _NUM2LETTER.get(str(s), str(s))
    return [norm(l) for l in labels].index(norm(answer_key))


def load_mc_examples(task, limit, seed, cache_dir):
    from datasets import load_dataset
    examples = []
    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation", cache_dir=cache_dir)
        for ex in ds:
            ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
            examples.append({"query": hs_preprocess(ex["activity_label"] + ": " + ctx),
                             "choices": [hs_preprocess(e) for e in ex["endings"]],
                             "gold": int(ex["label"])})
    elif task in ("arc_easy", "arc_challenge"):
        name = {"arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge"}[task]
        ds = load_dataset("allenai/ai2_arc", name, split="test", cache_dir=cache_dir)
        for ex in ds:
            examples.append({"query": "Question: " + ex["question"] + "\nAnswer:",
                             "choices": list(ex["choices"]["text"]),
                             "gold": arc_gold(ex["choices"]["label"], ex["answerKey"])})
    else:
        raise ValueError(f"Unknown benchmark: {task}")
    if limit is not None and limit < len(examples):
        examples = random.Random(seed).sample(examples, limit)
    return examples


@torch.no_grad()
def score_choices(model, tok, query, choices, device, context_length, eot):
    """Summed log-probability of each choice given the query. Contexts start with <|endoftext|>, the way
    every document did during pretraining. Right-padding is safe: a causal model ignores later positions."""
    ctx = [eot] + tok(query, add_special_tokens=False)["input_ids"]
    seqs, spans = [], []
    for c in choices:
        cont = tok(" " + c, add_special_tokens=False)["input_ids"]
        keep = max(1, context_length - len(cont))
        c_ctx = ctx[-keep:]
        seqs.append(c_ctx + cont)
        spans.append((len(c_ctx), len(cont)))
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), eot, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(device)
    with autocast(device):
        logits = model(x)
    logp = torch.log_softmax(logits.float(), dim=-1)
    scores = []
    for i, (c0, cl) in enumerate(spans):
        tgt = x[i, c0:c0 + cl]
        lp = logp[i, c0 - 1:c0 - 1 + cl].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores.append(lp.sum().item())
    return scores


def run_mc(model, tok, examples, device, context_length, eot):
    ok = ok_norm = 0
    for ex in tqdm(examples, desc="  mc", leave=False):
        scores = score_choices(model, tok, ex["query"], ex["choices"], device, context_length, eot)
        norm = [s / max(len(c), 1) for s, c in zip(scores, ex["choices"])]      # per-character normalisation
        ok += int(max(range(len(scores)), key=lambda i: scores[i]) == ex["gold"])
        ok_norm += int(max(range(len(norm)), key=lambda i: norm[i]) == ex["gold"])
    n = len(examples)
    stderr = lambda p: math.sqrt(p * (1 - p) / max(n - 1, 1))
    return {"n": n, "acc": ok / n, "acc_stderr": stderr(ok / n),
            "acc_norm": ok_norm / n, "acc_norm_stderr": stderr(ok_norm / n)}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}"
    return str(v)


def report_rows(results):
    """[(label, getter)] -> rows of (label, pretrained, sft, delta)."""
    spec = []
    for split in ("test", "replay_val"):
        spec += [(f"loss/{split}/nll_all", ("loss", split, "nll_all")),
                 (f"loss/{split}/ppl_all", ("loss", split, "ppl_all"))]
        if split == "test":
            spec += [("loss/test/nll_content (assistant text, no stop tokens)", ("loss", "test", "nll_content")),
                     ("loss/test/ppl_content", ("loss", "test", "ppl_content")),
                     ("loss/test/nll_im_end (stop token)", ("loss", "test", "nll_im_end")),
                     ("loss/test/p_im_end (prob. of true stop token)", ("loss", "test", "p_im_end"))]
    for k in ("stop_rate", "hit_max_rate", "mean_new_tokens", "median_new_tokens", "mean_rep4", "looping_rate",
              "leak_im_start_rate"):
        spec.append((f"gen/{k}", ("generation", k)))
    for task in ("hellaswag", "arc_easy", "arc_challenge"):
        spec += [(f"mc/{task}/acc", ("mc", task, "acc")), (f"mc/{task}/acc_norm", ("mc", task, "acc_norm")),
                 (f"mc/{task}/n", ("mc", task, "n"))]

    def get(res, path):
        cur = res
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        return cur

    rows = []
    for label, path in spec:
        a, b = get(results["pretrained"], path), get(results["sft"], path)
        if a is None and b is None:
            continue
        delta = (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        rows.append((label, a, b, delta))
    return rows


def render_table(rows, title):
    w = max(len(r[0]) for r in rows)
    lines = [title, "", f"{'metric'.ljust(w)} | {'pretrained':>12} | {'sft':>12} | {'delta':>10}", "-" * (w + 42)]
    for label, a, b, d in rows:
        lines.append(f"{label.ljust(w)} | {fmt(a):>12} | {fmt(b):>12} | {fmt(d):>10}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", default="/workspace/checkpoints/checkpoints_2026-09-15",
                   help="Checkpoint file, or a directory (the highest-step model_step_*.pt in it is used)")
    p.add_argument("--sft", default="/workspace/checkpoints_sft/checkpoints_2026-10-07")
    p.add_argument("--sft_data_dir", default="/workspace/sft_data", help="Output of prepare_sft_data.py")
    p.add_argument("--sft_dataset_path", default="/workspace/smoltalk_filtered",
                   help="Filtered smol-smoltalk DatasetDict (load_from_disk); source of held-out test prompts")
    p.add_argument("--tokenizer_path", default="/workspace/tokenizer_cache/cosmo2-tokenizer")
    p.add_argument("--context_length", type=int, default=1152)
    p.add_argument("--out_dir", default="/workspace/eval_results")
    p.add_argument("--hf_cache_dir", default="/tmp/hf_cache", help="Local cache for benchmark datasets (avoids /workspace)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--batch_size", type=int, default=32, help="Rows per batch for the loss eval (lower if out of memory)")
    p.add_argument("--loss_limit", type=int, default=None, help="Max rows per split (default: the whole split)")
    p.add_argument("--gen_num_prompts", type=int, default=100, help="Held-out test prompts (hand-written ones are added)")
    p.add_argument("--gen_max_new_tokens", type=int, default=512)
    p.add_argument("--gen_max_prompt_tokens", type=int, default=300)
    p.add_argument("--gen_temperature", type=float, default=0.0,
                   help="0 = greedy (default; deterministic, best for comparing checkpoints); > 0 = sampling")
    p.add_argument("--gen_top_p", type=float, default=1.0, help="Nucleus-sampling cutoff; only used when --gen_temperature > 0")
    p.add_argument("--gen_seed", type=int, default=123, help="Sampling seed (prompt i uses seed + i)")
    p.add_argument("--mc_tasks", default="hellaswag,arc_easy,arc_challenge")
    p.add_argument("--mc_limit", type=int, default=None, help="Max examples per benchmark (default: all)")
    p.add_argument("--skip_loss", action="store_true")
    p.add_argument("--skip_gen", action="store_true")
    p.add_argument("--skip_mc", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Tiny run to check that everything works end to end")
    args = p.parse_args()

    if args.smoke:
        args.loss_limit, args.gen_num_prompts, args.gen_max_new_tokens, args.mc_limit = 64, 4, 32, 20
        args.out_dir = args.out_dir.rstrip("/") + "_smoke"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    im_start, im_end, eot = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    special = (im_start, im_end, eot)

    ckpts = {"pretrained": resolve_checkpoint(args.pretrained), "sft": resolve_checkpoint(args.sft)}
    for k, v in ckpts.items():
        logging.info(f"{k}: {v}")

    # ---- shared inputs (identical for both models) ----
    row_sets = {}
    if not args.skip_loss:
        for split in ("test", "replay_val"):
            tp = os.path.join(args.sft_data_dir, f"{split}_tokens.npy")
            if os.path.exists(tp):
                row_sets[split] = (np.load(tp, mmap_mode="r"),
                                   np.load(os.path.join(args.sft_data_dir, f"{split}_mask.npy"), mmap_mode="r"))
            else:
                logging.warning(f"{tp} not found: skipping the {split} loss.")
    prompts = [] if args.skip_gen else build_prompts(args, tok)
    mc_data = {}
    if not args.skip_mc:
        for task in [t.strip() for t in args.mc_tasks.split(",") if t.strip()]:
            try:
                mc_data[task] = load_mc_examples(task, args.mc_limit, args.seed, args.hf_cache_dir)
                logging.info(f"{task}: {len(mc_data[task])} examples")
            except Exception as e:
                logging.warning(f"Could not load benchmark {task}: {e!r} (skipping it)")

    # ---- evaluate one model at a time so only one is on the GPU ----
    results, all_records = {}, {}
    for name, path in ckpts.items():
        logging.info(f"===== {name} =====")
        model, info = load_model(path, args.context_length, device)
        res = {"checkpoint": path, "global_step": info["global_step"]}
        if row_sets:
            res["loss"] = {}
            for split, (toks, mask) in row_sets.items():
                logging.info(f"loss on {split} ...")
                res["loss"][split] = eval_loss(model, toks, mask, device, args.batch_size, args.loss_limit, im_end, eot)
        if prompts:
            logging.info(f"generating for {len(prompts)} prompts ...")
            res["generation"], all_records[name] = run_generation(model, tok, prompts, args, device, special)
        if mc_data:
            res["mc"] = {}
            for task, examples in mc_data.items():
                logging.info(f"benchmark {task} ...")
                res["mc"][task] = run_mc(model, tok, examples, device, args.context_length, eot)
        results[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- outputs ----
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    if prompts:
        with open(os.path.join(args.out_dir, "generations.jsonl"), "w") as f:
            for i, pr in enumerate(prompts):
                f.write(json.dumps({**pr, "pretrained": all_records["pretrained"][i], "sft": all_records["sft"][i]}) + "\n")
    decoding = ""
    if prompts:
        decoding = (" | greedy" if args.gen_temperature <= 0 else
                    f" | sampled: temperature={args.gen_temperature}, top_p={args.gen_top_p}, seed={args.gen_seed}")
        decoding += f", max_new_tokens={args.gen_max_new_tokens}"
    table = render_table(report_rows(results), "Pretrained vs fine-tuned" + decoding +
                         (" (SMOKE RUN: tiny samples)" if args.smoke else ""))
    notes = ("\n\nNotes: nll = mean negative log-likelihood per token (lower is better); delta = sft - pretrained.\n"
             "The pretrained model never saw the chat format, so it is expected to do badly on the chat metrics; the "
             "informative comparisons are replay_val loss and the mc/* accuracies (forgetting) and the stop-token numbers.")
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write("```\n" + table + "\n```" + notes + "\n")
    print("\n" + table + notes)
    print(f"\nSaved results.json, report.md" + (", generations.jsonl" if prompts else "") + f" to {args.out_dir}")


if __name__ == "__main__":
    main()