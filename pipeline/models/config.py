"""
Settings of all methods.
"""
SEED = 809

# TF-IDF
TFIDF = dict(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)   # fitted on the group texts

# SBERT
SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"
CHUNK_WORDS = 250                     # chunk size, below the model's 384 word-piece limit

# number of groups per text
TOP_K = {"course": 10, "hwkz": 5}     # TF-IDF and SBERT: fixed k per text type
RAG_CANDIDATES = 30                   # SBERT groups offered to the LLM in RAG
MAX_GROUPS = {"course": 10, "hwkz": 5}   # most groups an LLM may choose: the same k per text type

# LLMs
LLMS = {"qwen3": "mlx-community/Qwen3-8B-4bit", "gemini": "gemini-3.5-flash-lite"}

# prompt (same for both LLMs and both approaches)
SYSTEM = ("You are an expert in skills and the labour market who helps align higher education with the labour "
          "market. You classify texts into ESCO skill groups.")
TEXT_KIND = {"course": "the curriculum of a Dutch higher professional education bachelor programme",
             "hwkz": "a graduate's description of their current job"}
RULES = ("Choose the {what} that the text explicitly mentions or that are necessarily implied by "
         "a task in the text. Do not guess from a job title, employer or programme name alone. "
         "Choose at most the {k} most relevant {what}. Answer only with JSON: {{\"ids\": [numbers]}}. "
         "Use {{\"ids\": []}} if none apply.")
