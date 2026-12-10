"""
All method settings. Frozen for the gold run (PROJECT_NOTES.md, FROZEN METHOD).
"""
SEED = 809

# TF-IDF
TFIDF = dict(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=2)

# SBERT
SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"
CHUNK_WORDS = 250                     # chunk size, below the model's 384 word-piece limit

# number of groups per text
TOP_K = {"course": 8, "hwkz": 2}      # TF-IDF and SBERT
RAG_CANDIDATES = 30                   # SBERT groups offered to the LLM in RAG
MAX_GROUPS = 10                       # most groups an LLM may choose

# LLMs
LLMS = {"qwen3": "mlx-community/Qwen3-8B-4bit", "gemini": "gemini-3.5-flash-lite"}

# prompt (same for both LLMs and both approaches)
SYSTEM = "You are an expert in skills and the labour market. You classify texts into ESCO skill groups."
TEXT_KIND = {"course": "the curriculum of a Dutch higher professional education bachelor programme",
             "hwkz": "a graduate's description of their current job"}
RULES = ("Choose the {what} that the text explicitly mentions or that are necessarily implied by "
         "a task in the text. Do not guess from a job title, employer or programme name alone. "
         "If a broad and a more specific {what_one} both apply, choose the more specific one. "
         "Choose at most {k}. Answer only with JSON: {{\"ids\": [numbers]}}. Use {{\"ids\": []}} if none apply.")
