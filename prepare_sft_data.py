"""
Builds the static fine-tuning dataset used by sft_script.py.

Output (in --out_dir), for each split (train, test, replay_val):
    {split}_tokens.npy : uint16 array, shape (N_rows, context_length + 1)
    {split}_mask.npy   : uint8  array, same shape. 1 = this token is a loss target, 0 = ignore.
    {split}_meta.json  : row counts and token counts
  Splits: "train" (SFT + replay mix), "test" (SFT only), "replay_val" (pretraining validation text).

Each row is a fixed-length packed sequence:
  * SFT rows   : several whole conversations packed together (never split across rows), padded with
                 <|endoftext|> (mask 0). Loss mask = assistant content + <|im_end|> (+ final <|endoftext|>).
  * Replay rows: raw pretraining text (cosmopedia / fineweb-edu) packed exactly as in pretraining
                 (docs separated by <|endoftext|>), mask = all 1s.

The train split mixes the two so that replay rows are --replay_fraction of all rows. The test split
is SFT-only (no replay) so eval numbers are a clean instruction-following signal.

Limitations:
- Long conversations are dropped (any conversation longer than context_length+1 = 1153 tokens)
- When there is more than one conversation packed in the same row, the model can see the previous conversation 
when it is generating for the next token. This is fairly standard for packing (a solution for this is masking the previous conv).
- 

"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # we parallelize with processes; avoids fork warnings
import glob
import json
import random
import argparse
import logging
import multiprocessing as mp
import numpy as np

from datasets import load_from_disk
from transformers import AutoTokenizer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)

TOKEN_DTYPE = np.uint16   # vocab_size 50304 < 65536


# ---------------------------------------------------------------------------
# Conversation encoding
#   <|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n ... {a_last}<|im_end|><|endoftext|>
# Loss covers assistant content and its closing <|im_end|>; the very last assistant turn also
# trains <|endoftext|>. Role headers, user turns and the "\n" separators are masked.
# ---------------------------------------------------------------------------
def make_encoder(tok):
    IM_START, IM_END, EOT = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    header_cache = {}

    def header(role):                       # "<|im_start|>{role}\n" is identical every time, so tokenize it once
        if role not in header_cache:
            header_cache[role] = [IM_START] + tok(role + "\n", add_special_tokens=False)["input_ids"]
        return header_cache[role]

    def encode(messages):
        asst_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if not asst_idx:
            return None, None
        last_asst = asst_idx[-1]
        used = messages[: last_asst + 1]    # anything after the last assistant turn is dropped
        # one batched tokenizer call per conversation instead of one call per message
        bodies = tok([m["content"] for m in used], add_special_tokens=False)["input_ids"]
        ids, mask = [], []
        for i, (m, body) in enumerate(zip(used, bodies)):
            h = header(m["role"])
            ids += h
            mask += [0] * len(h)
            if m["role"] == "assistant":
                ids += body + [IM_END]
                mask += [1] * (len(body) + 1)
                if i == last_asst:
                    ids += [EOT]
                    mask += [1]
                else:
                    ids += nl
                    mask += [0] * len(nl)
            else:
                tail = body + [IM_END] + nl
                ids += tail
                mask += [0] * len(tail)
        return ids, mask

    return encode, EOT


# ---------------------------------------------------------------------------
# Best-fit packing of whole examples into rows of length `row_len`
# ---------------------------------------------------------------------------
def pack_examples(examples, row_len, pad_id, max_open_bins=64, seed=0):
    """examples: list of (ids_array, mask_array). Returns (tokens[N,row_len], mask[N,row_len], n_dropped_too_long).
    Bin assignment uses only example lengths; rows are then filled directly into numpy arrays."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)

    done_bins = []     # each: list of example indices
    open_bins = []     # each: [used_len, [example indices]]
    dropped = 0
    for i in order:
        n = len(examples[i][0])
        if n > row_len:
            dropped += 1          # drop rather than truncate (truncation would cut off the stop tokens)
            continue
        # best fit: the open bin with the least remaining space that still fits this example
        best, best_space = None, None
        for b in open_bins:
            space = row_len - b[0]
            if space >= n and (best is None or space < best_space):
                best, best_space = b, space
        if best is None:
            if len(open_bins) >= max_open_bins:
                fullest = max(open_bins, key=lambda b: b[0])
                open_bins.remove(fullest)
                done_bins.append(fullest[1])
            best = [0, []]
            open_bins.append(best)
        best[0] += n
        best[1].append(i)
    done_bins.extend(b[1] for b in open_bins)

    tokens = np.full((len(done_bins), row_len), pad_id, dtype=TOKEN_DTYPE)
    masks = np.zeros((len(done_bins), row_len), dtype=np.uint8)
    for r, idxs in enumerate(done_bins):
        pos = 0
        for i in idxs:
            ids, m = examples[i]
            tokens[r, pos:pos + len(ids)] = ids
            masks[r, pos:pos + len(m)] = m
            pos += len(ids)
    # shuffle rows so bins closed early/late aren't ordered
    perm = np.random.default_rng(seed).permutation(len(tokens))
    return tokens[perm], masks[perm], dropped


# ---------------------------------------------------------------------------
# Replay rows from pretraining shards (webdataset .tar files containing tokens.npy)
# ---------------------------------------------------------------------------
def list_shards(dirs, label):
    """All .tar shards under each directory; raises early (before any expensive work) if a directory has none."""
    out = {}
    for d in dirs:
        shards = sorted(glob.glob(os.path.join(d, "**", "*.tar"), recursive=True))
        if not shards:
            raise FileNotFoundError(f"[{label}] no .tar shards found under {d}")
        out[d] = shards
    return out


def sample_replay_rows(dirs, n_rows, row_len, seed=123, max_shards_per_dir=16):
    """
    Cuts n_rows packed sequences of row_len tokens out of the shards under `dirs`.
      * Each directory contributes in proportion to its number of shards (~ its share of the pretraining data when
        shards are similar in size), so the replay mix mirrors the pretraining mix of e.g. cosmopedia vs fineweb-edu.
      * Within a directory, rows are spread over up to `max_shards_per_dir` randomly chosen shards (instead of
        draining one shard), so the replay data isn't a single contiguous slice of the corpus.
    """
    import webdataset as wds
    rng = random.Random(seed)
    shards_by_dir = list_shards(dirs, "replay")
    total_shards = sum(len(v) for v in shards_by_dir.values())

    names = list(shards_by_dir)
    quotas = [int(round(n_rows * len(shards_by_dir[d]) / total_shards)) for d in names]
    quotas[-1] = n_rows - sum(quotas[:-1])

    all_rows = []
    for d, quota in zip(names, quotas):
        shards = rng.sample(shards_by_dir[d], len(shards_by_dir[d]))
        per_shard = -(-quota // min(len(shards), max_shards_per_dir))      # ceil
        rows_d = []
        for shard in shards:
            if len(rows_d) >= quota:
                break
            take = min(per_shard, quota - len(rows_d))
            got, buf = 0, []
            for (arr,) in wds.WebDataset(shard, shardshuffle=False).decode().to_tuple("tokens.npy"):
                buf.extend(np.asarray(arr).tolist())
                while len(buf) >= row_len and got < take:
                    rows_d.append(buf[:row_len])
                    buf = buf[row_len:]
                    got += 1
                if got >= take:
                    break
        if len(rows_d) < quota:
            raise RuntimeError(f"Only found {len(rows_d)} rows under {d}, needed {quota}")
        logging.info(f"  replay: {len(rows_d)} rows from {d} ({len(shards_by_dir[d])} shards available)")
        all_rows.extend(rows_d)
    tokens = np.asarray(all_rows, dtype=TOKEN_DTYPE)
    return tokens, np.ones_like(tokens, dtype=np.uint8)


# ---------------------------------------------------------------------------
_ENCODE = None   # set before the worker pool is created; forked workers inherit it


def _encode_np(messages):
    ids, mask = _ENCODE(messages)
    if ids is None:
        return None
    return np.asarray(ids, dtype=TOKEN_DTYPE), np.asarray(mask, dtype=np.uint8)   # compact to send back to the parent


def build_split(ds, encode, eot, row_len, seed, num_workers=1):
    global _ENCODE
    _ENCODE = encode
    messages = ds["messages"]
    if num_workers > 1:
        with mp.get_context("fork").Pool(num_workers) as pool:
            results = list(tqdm(pool.imap(_encode_np, messages, chunksize=256),
                                total=len(messages), desc="Encoding conversations"))
    else:
        results = [_encode_np(m) for m in tqdm(messages, desc="Encoding conversations")]
    examples = [r for r in results if r is not None]
    skipped_no_asst = len(results) - len(examples)
    logging.info(f"  encoded {len(examples)} conversations ({skipped_no_asst} skipped: no assistant turn)")
    return pack_examples(examples, row_len, pad_id=eot, seed=seed)


def save_split(out_dir, split, tokens, mask, extra):
    np.save(os.path.join(out_dir, f"{split}_tokens.npy"), tokens)
    np.save(os.path.join(out_dir, f"{split}_mask.npy"), mask)
    meta = {"rows": int(tokens.shape[0]), "row_len": int(tokens.shape[1]),
            "total_tokens": int(tokens.size), "loss_target_tokens": int(mask[:, 1:].sum()), **extra}
    with open(os.path.join(out_dir, f"{split}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    logging.info(f"[{split}] {meta}")
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_dataset_path", required=True,
                   help="Path passed to datasets.load_from_disk(): a DatasetDict with 'train' and 'test' (messages column)")
    p.add_argument("--tokenizer_path", default="/workspace/tokenizer_cache/cosmo2-tokenizer")
    p.add_argument("--replay_train_dirs", nargs="+", default=[],
                   help="Directories of pretraining .tar shards the replay rows are drawn from, e.g. "
                        "/workspace/shards/cosmopedia_shards /workspace/shards/fineweb_shards. Do NOT list held-out/validation dirs.")
    p.add_argument("--replay_val_dirs", nargs="*", default=[],
                   help="Directories of held-out pretraining shards (never trained on) for the forgetting monitor. "
                        "Leave empty to skip that eval set.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--context_length", type=int, default=1152,
                   help="Must equal the model's context length. Rows are context_length + 1 tokens (input/target shift).")
    p.add_argument("--replay_fraction", type=float, default=0.10,
                   help="Fraction of ALL train rows that are raw pretraining text (0.10 -> replay rows = SFT rows / 9)")
    p.add_argument("--replay_eval_rows", type=int, default=512,
                   help="Rows of pretraining *validation* text saved as split 'replay_val' (used to monitor forgetting). 0 disables.")
    p.add_argument("--num_workers", type=int, default=min(32, os.cpu_count() or 1),
                   help="Processes used to tokenize conversations")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()


    # Fail now, not after the (long) tokenization step, if a shard directory is wrong or empty
    if args.replay_fraction > 0:
        if not args.replay_train_dirs:
            p.error("--replay_fraction > 0 needs --replay_train_dirs (or pass --replay_fraction 0)")
        list_shards(args.replay_train_dirs, "replay_train")
    if args.replay_eval_rows > 0 and args.replay_val_dirs:
        list_shards(args.replay_val_dirs, "replay_val")

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    encode, eot = make_encoder(tok)
    row_len = args.context_length + 1

    dsd = load_from_disk(args.sft_dataset_path)

    logging.info("Packing train split...")
    tr_tokens, tr_mask, dropped = build_split(dsd["train"], encode, eot, row_len, args.seed, args.num_workers)
    n_sft = len(tr_tokens)

    n_replay = int(round(n_sft * args.replay_fraction / (1.0 - args.replay_fraction))) if args.replay_fraction > 0 else 0
    if n_replay > 0:
        logging.info(f"Sampling {n_replay} replay rows from pretraining shards...")
        rp_tokens, rp_mask = sample_replay_rows(args.replay_train_dirs, n_replay, row_len, seed=args.seed)
        tr_tokens = np.concatenate([tr_tokens, rp_tokens])
        tr_mask = np.concatenate([tr_mask, rp_mask])
        perm = np.random.default_rng(args.seed).permutation(len(tr_tokens))   # mix them up on disk too
        tr_tokens, tr_mask = tr_tokens[perm], tr_mask[perm]

    save_split(args.out_dir, "train", tr_tokens, tr_mask,
               {"sft_rows": n_sft, "replay_rows": n_replay, "dropped_too_long": dropped})

    logging.info("Packing test split...")
    te_tokens, te_mask, dropped_te = build_split(dsd["test"], encode, eot, row_len, args.seed, args.num_workers)
    save_split(args.out_dir, "test", te_tokens, te_mask, {"dropped_too_long": dropped_te})

    if args.replay_eval_rows > 0 and args.replay_val_dirs:
        logging.info("Sampling held-out pretraining rows for the forgetting monitor...")
        rv_tokens, rv_mask = sample_replay_rows(args.replay_val_dirs, args.replay_eval_rows, row_len, seed=args.seed)
        save_split(args.out_dir, "replay_val", rv_tokens, rv_mask, {})
    elif args.replay_eval_rows > 0:
        logging.warning("No --replay_val_dirs given: skipping the replay_val (forgetting monitor) eval set.")

    logging.info("Done. steps_per_epoch = train_rows // (batch_size * num_gpus * accumulation_steps)")


if __name__ == "__main__":
    main()


# To run this script:
# python prepare_sft_data.py --sft_dataset_path /workspace/smoltalk_filtered \
#     --out_dir /workspace/sft_data --replay_fraction 0.10 \
#     --replay_train_dirs /workspace/shards/cosmopedia_shards /workspace/shards/fineweb_shards \
#     --replay_val_dirs /workspace/shards/shards_holdout/cosmopedia /workspace/shards/shards_holdout/fineweb

