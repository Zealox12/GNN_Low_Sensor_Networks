from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "handoff_t0"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

N = 5
F = 7
T_IN = 24
T_OUT = 24
METEO_DIM = 2
SEED = 42

GAT_HIDDEN = 16
GAT_OUT = 16
GAT_HEADS = 2
LSTM_HIDDEN = 32
GRU_HIDDEN = 64
DROPOUT = 0.1