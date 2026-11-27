"""Central configuration for SentimentAI-PyTorch.

All paths are relative to the repository root (resolved with pathlib), so the
project runs unchanged from any machine or working directory.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

MODEL_PATH = MODELS_DIR / "best_model.pt"            # state_dict only
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
HF_DATASET = "stanfordnlp/imdb"        # official 25k train / 25k test (Maas et al., 2011)
# Fallback copy used only when Hugging Face cannot be reached (50k labelled reviews,
# NO official split -> a stratified hold-out test split is created instead).
CSV_URL = "https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv"
LOCAL_CSV = DATA_DIR / "IMDB-Dataset.csv"
DATA_SOURCE = "auto"                   # "auto" (HF first, then CSV) | "hf" | "csv"

SEED = 42
VAL_SIZE = 0.10                        # fraction of the full labelled pool (CSV mode) or of the train split (HF mode)
TEST_SIZE = 0.10                       # only used in CSV mode (no official test split)

LABEL2ID = {"negative": 0, "positive": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ----------------------------------------------------------------------------
# TF-IDF
# ----------------------------------------------------------------------------
MAX_FEATURES = 10_000
NGRAM_RANGE = (1, 2)
MIN_DF = 5
MAX_DF = 0.95
SUBLINEAR_TF = True
# words (letters/digits, optional internal apostrophe) plus "!" and "?" which carry sentiment.
# No stop-word list is used, so "not", "no", "never" are kept.
TOKEN_PATTERN = r"[a-z0-9]+(?:'[a-z]+)?|[!?]"

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
HIDDEN_DIMS = (256, 128, 64)
DROPOUTS = (0.3, 0.3, 0.2)
NUM_CLASSES = 2

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 30
PATIENCE = 5                           # early stopping on validation loss
MIN_DELTA = 0.0
WEIGHT_DECAY = 1e-4
SCHEDULER_FACTOR = 0.5                 # ReduceLROnPlateau
SCHEDULER_PATIENCE = 2


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
