"""
Zero-shot (all 420 groups in the prompt) and RAG (only the SBERT candidates, shuffled) with Qwen3-8B (local, MLX) or
Gemini (API). Both use the same prompt and group texts. Runs can be resumed.
"""
import json
import os
import re
import time
import zlib

import pandas as pd

from .config import LLMS, MAX_GROUPS, RULES, SEED, SYSTEM, TEXT_KIND

IDS_SCHEMA = {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
              "required": ["ids"], "additionalProperties": False}


class OpenModel:
    """Open model (MLX, local): greedy decoding, thinking off, at most 200 answer tokens."""
    def __init__(self, name):
        from mlx_lm import generate, load
        self.model, self.tokenizer = load(name)
        self.generate, self.name = generate, name

    def __call__(self, user):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                    enable_thinking=False)
        t0 = time.time()
        answer = self.generate(self.model, self.tokenizer, prompt=prompt, max_tokens=200)
        return {"answer": answer, "seconds": time.time() - t0, "prompt_tokens": len(self.tokenizer.encode(prompt)),
                "output_tokens": len(self.tokenizer.encode(answer)), "thought_tokens": 0, "model": self.name}


class ClosedModel:
    """Closed model (Gemini API): thinking level "minimal", JSON schema output, store=False; retries on API errors."""
    def __init__(self, name):
        from google import genai
        self.client, self.name = genai.Client(), name   # key from GEMINI_API_KEY

    def __call__(self, user):
        tries = 6
        for attempt in range(1, tries + 1):
            try:
                t0 = time.time()
                r = self.client.interactions.create(
                    model=self.name,
                    system_instruction=SYSTEM,
                    input=user,
                    generation_config={"thinking_level": "minimal"},
                    response_format={"type": "text", "mime_type": "application/json", "schema": IDS_SCHEMA},
                    store=False)
                break
            except Exception as e:
                msg = " ".join(str(e).split())
                limited = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if any(f"code: {c}" in msg or f"'code': {c}" in msg or f" {c} " in f" {msg} " for c in (400, 401, 403, 404)):
                    raise SystemExit(f"API request rejected (not retried): {msg[:300]}")
                if attempt == tries:
                    raise SystemExit(f"API keeps refusing after {tries} tries: {msg[:200]}\n"
                                     "Finished texts are saved; run the same command again to continue.")
                wait = 65 if limited else min(60, 20 * attempt)
                print(f"  {'rate limit (429)' if limited else 'API error'}: {msg[:150]} | retry {attempt} in {wait} s", flush=True)
                time.sleep(wait)
        u = getattr(r, "usage", None)
        tokens = lambda field: getattr(u, field, None) or 0
        return {"answer": r.output_text or "", "seconds": time.time() - t0,
                "prompt_tokens": tokens("total_input_tokens"), "output_tokens": tokens("total_output_tokens"),
                "thought_tokens": tokens("total_thought_tokens"), "model": getattr(r, "model", None) or self.name}


def text_seed(text_id):
    """Seed for shuffling the RAG candidates of one text: the same for every model and every run."""
    return (zlib.crc32(text_id.encode()) + SEED) % 2**32


def ask(llm, text, text_type, options, what, k, label=""):
    listing = "\n".join(f"[{i}] {label}" for i, label in options)
    rules = RULES.format(what=what, k=k)
    r = llm(f"{what.capitalize()}:\n{listing}\n\nText ({TEXT_KIND[text_type]}):\n{text}\n\n" + rules)
    r["n_options"] = len(options)
    print(f"  {label}: {r['seconds']:.0f} s, {r['thought_tokens']} thought tokens", flush=True)
    return r


def degenerate(ids, n_options=None):
    """True if the answer counts through the options (1, 2, 3, ...) or takes almost all of them."""
    run = longest = 1 if ids else 0
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if b == a + 1 else 1
        longest = max(longest, run)
    almost_all = n_options is not None and len(set(ids)) >= max(10, 0.9 * n_options)
    return longest >= 10 or almost_all


def raw_ids(answer):
    return [int(i) for i in re.findall(r"\d+", answer.split("ids", 1)[-1])]


def parse(answer, valid_ids, k):
    """Chosen ids, or None if the answer has no readable JSON (then nothing is predicted for the text)."""
    if not isinstance(answer, str):
        return None
    decoder = json.JSONDecoder()
    obj = None
    for m in re.finditer(r"\{", answer):
        try:
            cand, _ = decoder.raw_decode(answer, m.start())
        except ValueError:
            continue
        if isinstance(cand, dict) and "ids" in cand:
            obj = cand
            break
    if obj is None or not isinstance(obj["ids"], list):
        return None
    ids = []
    for x in obj["ids"]:
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            ids.append(x)
        elif isinstance(x, str):
            try:
                ids.append(int(x.strip()))
            except ValueError:
                return None
        else:
            return None
    return [i for i in dict.fromkeys(ids) if i in valid_ids][:k]


def load_env(path):
    """Read KEY=VALUE lines from the project .env file (git-ignored) into the environment."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not line.lstrip().startswith("#"):
                key = key.strip().removeprefix("export ").strip()
                if not os.environ.get(key):                 # also when the variable exists but is empty
                    os.environ[key] = value.strip().strip('"').strip("'")


def atomic_write(path, write_fn):
    """Write via a sibling temporary file and replace, so an interrupted write never corrupts the file."""
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def combine_rows(old, new, drop_mask):
    """Rows of an earlier output not replaced by this run, plus the new rows."""
    if old is None:
        return new
    parts = [x for x in (old[~drop_mask], new) if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else new


def make_llm(tag):
    """tag: qwen3 (open model) or gemini (closed model)."""
    return OpenModel(LLMS[tag]) if tag == "qwen3" else ClosedModel(LLMS[tag])


def check_paid(tag):
    """Graduate (HBO Monitor) texts go to the API only with a paid-tier key (data agreement):
    the .env file must confirm it with GEMINI_PAID_TIER=yes."""
    if tag == "gemini" and os.environ.get("GEMINI_PAID_TIER", "").lower() != "yes":
        raise SystemExit("Graduate (HBO Monitor) texts may only be sent with a paid-tier key (data agreement): "
                         "add GEMINI_PAID_TIER=yes to .env once the key is billing-enabled.")


def run(llm, tag, texts, cands, groups, out_dir, pred_dir, log_name="llm_log", approaches=("zeroshot", "rag"), resume=False,
        save_every=1):
    """Zero-shot and/or RAG (approaches) for every text. The log and predictions are checkpointed atomically every `save_every`
    texts (and on exit), keeping rows of other texts and methods in existing files so an interrupted run can
    continue with resume=True.
    groups: the zero-shot list (texts.zero_shot_groups); cands: the RAG candidates (sbert.rank_outputs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    methods = [f"{a}_{tag}" for a in approaches]
    required = set(methods)
    log_path = out_dir / f"{log_name}_{tag}.csv"
    old_log = pd.read_csv(log_path) if log_path.exists() else None
    if resume and old_log is not None and len(old_log):
        by_text = old_log.groupby("text_id")["method"].agg(set)
        already_done = by_text[by_text.map(required.issubset)].index
        texts = texts[~texts["text_id"].isin(already_done)]
        print(f"resume: {len(texts)} texts left")
    old_preds = {}
    for method in methods:
        p = pred_dir / f"preds_{method}.parquet"
        old_preds[method] = pd.read_parquet(p) if p.exists() else None

    all_options = list(enumerate(groups["text"], start=1))            # zero-shot: all groups, name + description
    group_text = dict(zip(groups["l3_uri"], groups["text"]))
    log, preds = [], {method: [] for method in methods}

    def record(t, method, calls, ids):
        log.append({"text_id": t["text_id"], "text_type": t["text_type"], "method": method,
                    "model": calls[-1]["model"], "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                    "output_tokens": sum(c["output_tokens"] for c in calls),
                    "thought_tokens": sum(c["thought_tokens"] for c in calls),
                    "seconds": round(sum(c["seconds"] for c in calls), 1), "valid_json": ids is not None,
                    "degenerate": any(degenerate(raw_ids(c["answer"]), c["n_options"]) for c in calls),
                    "n_groups": len(ids) if ids else 0,
                    "answer": " | ".join(c["answer"].strip() for c in calls)[:200]})

    last_saved = 0

    def save(done):
        nonlocal last_saved
        if not done or len(done) == last_saved:
            return
        log_drop = None if old_log is None else (old_log["text_id"].isin(done) & old_log["method"].isin(required))
        out_log = combine_rows(old_log, pd.DataFrame(log), log_drop)
        atomic_write(log_path, lambda p: out_log.to_csv(p, index=False))
        for method, rows in preds.items():
            path = pred_dir / f"preds_{method}.parquet"
            old_p = old_preds[method]
            pred_drop = None if old_p is None else old_p["text_id"].isin(done)
            out_p = combine_rows(old_p, pd.DataFrame(rows, columns=["text_id", "l3_uri", "score"]), pred_drop)
            atomic_write(path, lambda p: out_p.to_parquet(p, index=False))
        last_saved = len(done)

    done = set()                         # checkpointed atomically so a stopped run loses nothing
    try:
        for _, t in texts.iterrows():
            k = MAX_GROUPS[t["text_type"]]
            if "zeroshot" in approaches:         # zero-shot: all 420 groups in one call
                r0 = ask(llm, t["text"], t["text_type"], all_options, "skill groups", k, f"{t['text_id']} zero-shot")
                ids0 = parse(r0["answer"], set(range(1, len(groups) + 1)), k)
                for i in ids0 or []:
                    preds[f"zeroshot_{tag}"].append({"text_id": t["text_id"], "l3_uri": groups["l3_uri"].iat[i - 1], "score": 1.0})
                record(t, f"zeroshot_{tag}", [r0], ids0)

            if "rag" in approaches:              # RAG: shuffled candidates
                c = cands[cands["text_id"] == t["text_id"]]
                if "rank" in c.columns:
                    c = c.sort_values("rank")
                c = c.sample(frac=1, random_state=text_seed(t["text_id"]))
                options = list(enumerate(c["l3_uri"].map(group_text), start=1))  # name + description, as in zero-shot
                r = ask(llm, t["text"], t["text_type"], options, "skill groups", k, f"{t['text_id']} RAG")
                ids = parse(r["answer"], set(range(1, len(c) + 1)), k)
                for i in ids or []:
                    preds[f"rag_{tag}"].append({"text_id": t["text_id"], "l3_uri": c["l3_uri"].iat[i - 1], "score": 1.0})
                record(t, f"rag_{tag}", [r], ids)
            print(f"{t['text_id']:<40} " + " | ".join(f"{x['method']} {x['seconds']:5.1f} s {x['n_groups']} groups"
                                                       for x in log[-len(methods):]))
            done.add(t["text_id"])
            if len(done) % max(1, save_every) == 0:
                save(done)
    finally:
        save(done)

    if not done:
        print("nothing to run")
        return
    log = pd.read_csv(log_path)
    log = log[log["text_id"].isin(done) & log["method"].isin(required)]
    print("model ids:", sorted(log["model"].unique()))
    print(log.groupby(["method", "text_type"]).agg(texts=("text_id", "size"), median_seconds=("seconds", "median"),
                                                   prompt_tokens=("prompt_tokens", "sum"),
                                                   output_tokens=("output_tokens", "sum"),
                                                   thought_tokens=("thought_tokens", "sum"),
                                                   valid_json=("valid_json", "mean"),
                                                   degenerate=("degenerate", "sum"), median_groups=("n_groups", "median")))
