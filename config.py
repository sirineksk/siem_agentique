"""Shared constants and paths (single source of truth for the whole project)."""
from pathlib import Path

# Reproducibility
SEED = 42

# Windows: 10 consecutive flows of the same source, no overlap
WINDOW_SIZE = 10
WINDOW_STRIDE = 10

# Split of the windows: train / validation / test
SPLIT = (0.6, 0.2, 0.2)

# Size limits for slow or low-memory machines (None = no limit)
MAX_ROWS = None
MAX_WINDOWS_TRAIN = None

# Possible responses, always in this order
ACTIONS = ["ALLOW", "ALERT", "BLOCK_IP", "ISOLATE_HOST"]

# Action label of a window, derived from its attack category (documented assumption)
ATTACK_ACTION_MAP = {
    "Normal": "ALLOW",
    "Analysis": "ALERT",
    "Fuzzers": "ALERT",
    "Reconnaissance": "ALERT",
    "Generic": "BLOCK_IP",
    "DoS": "BLOCK_IP",
    "Exploits": "ISOLATE_HOST",
    "Backdoors": "ISOLATE_HOST",
    "Shellcode": "ISOLATE_HOST",
    "Worms": "ISOLATE_HOST",
}

# Paths, relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
