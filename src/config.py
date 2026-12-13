"""Central configuration. Every fixed value from PREREGISTRATION.md lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RUBRIC_DIR = ROOT / "rubric"
RESULTS = ROOT / "results"

# --- Data source -------------------------------------------------------------
ELLIPSE_REPO = "https://github.com/scrosseye/ELLIPSE-Corpus.git"
ELLIPSE_DIR = DATA_RAW / "ELLIPSE-Corpus"
TRAIN_FILE = "ELLIPSE_Final_github_train.csv"
TEST_ZIP = "ELLIPSE_Final_github_test.zip"
TEST_FILE = "ELLIPSE_Final_github_test.csv"
TEST_ZIP_PASSWORD = b"ellipse_test"  # published in the corpus README
RUBRIC_DOCX = "ELL_Rubrics.docx"

# --- Criteria (fixed order used in prompts and analysis) ---------------------
CRITERIA = ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
STRATIFY_COL = "Overall"

# --- Seeds ---------------------------------------------------------------------
SEED = 42                      # split, test sample, dev sample, A/B order, bootstrap
RUN_SEEDS = [1, 2, 3, 4, 5]    # decoding seed for run r (same in both conditions)

# --- Sampling ------------------------------------------------------------------
MIN_TEST_SHARE = 0.20          # official test file used if it holds >= 20% of corpus
N_TEST = 200                   # fixed, not changed
N_DEV = 20                     # max essays from the training portion for development
N_RUNS = len(RUN_SEEDS)

# --- Model and decoding --------------------------------------------------------
MODEL_TAG = "qwen2.5:7b-instruct-q4_K_M"
OLLAMA_URL = "http://localhost:11434"
THINK_DECODING = {"num_ctx": 12288, "num_predict": 8192}  # reasoning run: room for the thinking tokens
DECODING = {
    "temperature": 0.7,
    "top_p": 1.0,
    "num_ctx": 8192,
    "num_predict": 2048,
}
MAX_RETRIES = 2                # extra attempts after a failed (invalid/incomplete) output

# --- Conditions ----------------------------------------------------------------
CONDITIONS = {
    "A": ["evidence", "justification", "score", "confidence"],   # evidence-first
    "B": ["score", "confidence", "justification", "evidence"],   # score-first
}
MIN_QUOTES, MAX_QUOTES = 1, 3

# --- Scores ----------------------------------------------------------------------
SCORE_MIN, SCORE_MAX, SCORE_STEP = 1.0, 5.0, 0.5

# --- Analysis --------------------------------------------------------------------
N_BOOTSTRAP = 10_000
ALPHA = 0.05
N_MANUAL_REVIEW_PER_CONDITION = 30

# Human inter-rater reliability reported by Crossley et al. (2023), Table 1
# (Cohen's kappa, unweighted, pre-adjudication, 8,890-essay corpus before pruning)
PAPER_CEILING_KAPPA = {
    "Cohesion": 0.562, "Syntax": 0.559, "Vocabulary": 0.518,
    "Phraseology": 0.561, "Grammar": 0.593, "Conventions": 0.580,
}
