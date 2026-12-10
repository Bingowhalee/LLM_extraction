"""
Shared translation settings and functions for silver steps 3 (curricula fields) and 5 (HBO Monitor).
Not a pipeline step itself.

Model: Unbabel/TowerInstruct-7B-v0.2, local, MLX 4-bit, greedy decoding, prompt from the
model card. Chosen over opus-mt-nl-en on a 200-sentence QA sample (outputs/qa/mt_compare.csv).

Setup (Apple Silicon, once):
    pip install mlx-lm lingua-language-detector
    mlx_lm.convert --hf-path Unbabel/TowerInstruct-7B-v0.2 -q --mlx-path models/tower-7b-v0.2-4bit

- Texts already in English (lingua, EN_CONFIDENCE, no Dutch part) are copied, not translated.
- Input normalisation (quotes, dashes) in mt_input; the original text is unchanged.
- Cache: data/silver/translation_cache.parquet, keyed by (model, revision, mt_input).
- Output is used as it is, no manual corrections; truncated = output reached MAX_NEW_TOKENS.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[2]
SILVER = PROJECT / "data" / "silver"
DB_PATH = PROJECT / "data" / "warehouse.duckdb"
CACHE_PATH = SILVER / "translation_cache.parquet"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_NAME = "Unbabel/TowerInstruct-7B-v0.2"
MODEL_PATH = PROJECT / "models" / "tower-7b-v0.2-4bit"   # made with mlx_lm.convert (see top)
PROMPT = "Translate the following text from Dutch into English.\nDutch: {text}\nEnglish:"
MAX_NEW_TOKENS = 512
SAVE_EVERY = 100
EN_CONFIDENCE = 0.90      # copy instead of translate when lingua is this sure the text is English


# ---------------------------------------------------------------------------
# Model input normalisation
# ---------------------------------------------------------------------------
QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
                        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"'})
DASH = re.compile(r"\s*[\u2013\u2014]\s*")


def mt_input(text):
    """Text given to the model: straight quotes, ' - ' for dashes, trailing dash removed."""
    t = text.translate(QUOTES)
    t = DASH.sub(" - ", t).strip()
    t = re.sub(r"\s+-$", "", t)
    return re.sub(r"\s+", " ", t)


# ---------------------------------------------------------------------------
# Language check
# ---------------------------------------------------------------------------
detector = LanguageDetectorBuilder.from_languages(Language.DUTCH, Language.ENGLISH).build()


def english_confidence(text):
    return detector.compute_language_confidence(text, Language.ENGLISH)


# Frequent Dutch words that betray a mixed text ('Fashion & Design en Fashion & Branding')
DUTCH_MARKERS = {"en", "het", "een", "van", "voor", "met", "je", "jij", "bij", "naar", "zijn",
                 "wordt", "worden", "ook", "als", "om", "te", "die", "dat", "niet", "op", "uit",
                 "aan", "tot", "technische", "technisch", "medewerker", "opleiding"}


def has_dutch_part(text):
    """Mixed texts ('... onderhoudsplanner; technisch vlieger; aviation logistics specialist')
    contain a Dutch section or Dutch function words: those are translated, not copied."""
    words = {w.lower().strip(".,;:()!?") for w in text.split()}
    if words & DUTCH_MARKERS:
        return True
    return any(r.language == Language.DUTCH for r in detector.detect_multiple_languages_of(text))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def weights_fingerprint(path):
    """sha256 of the converted weight files: identifies the exact model used (mt_revision)."""
    h = hashlib.sha256()
    for f in sorted(Path(path).glob("*.safetensors")):
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    return "sha256:" + h.hexdigest()[:16]


def load_model(path):
    from mlx_lm import load
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Model folder {path} not found. Convert it first:\n"
                         f"  mlx_lm.convert --hf-path {MODEL_NAME} -q --mlx-path {path}")
    model, tokenizer = load(str(path))
    revision = weights_fingerprint(path)
    print(f"  model {MODEL_NAME} (MLX 4-bit, {path.name}) @ {revision}")
    return model, tokenizer, revision


def translate_one(text, model, tokenizer):
    from mlx_lm import generate
    msg = [{"role": "user", "content": PROMPT.format(text=text)}]
    prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=MAX_NEW_TOKENS, verbose=False)
    out = out.replace("<|im_end|>", "").strip()
    out = re.sub(r"^English:\s*", "", out)
    truncated = len(tokenizer.encode(out)) >= MAX_NEW_TOKENS
    return out, truncated


# ---------------------------------------------------------------------------
# Cache: one row per (model, revision, mt_input)
# ---------------------------------------------------------------------------
CACHE_COLS = ["mt_model", "mt_revision", "mt_input", "text_en", "truncated"]


def load_cache():
    if not CACHE_PATH.exists():
        return pd.DataFrame(columns=CACHE_COLS)
    cache = pd.read_parquet(CACHE_PATH)
    if "mt_input" not in cache.columns:          # oldest cache: the model input was text_nl
        cache = cache.rename(columns={"text_nl": "mt_input"})
    return cache[CACHE_COLS].drop_duplicates(["mt_model", "mt_revision", "mt_input"], keep="last")


def save_cache(cache, new_rows):
    cache = pd.concat([cache, pd.DataFrame(new_rows, columns=CACHE_COLS)], ignore_index=True)
    SILVER.mkdir(parents=True, exist_ok=True)
    cache.to_parquet(CACHE_PATH, index=False)
    return cache
