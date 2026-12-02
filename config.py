from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
VARIANT_DATA_DIRS = {
    "A": PROJECT_ROOT / "data" / "processed" / "data_A_baseline",
    "B": PROJECT_ROOT / "data" / "processed" / "data_B_log_transform",
    "C": PROJECT_ROOT / "data" / "processed" / "data_C_clipped_log_transform",
    "D": PROJECT_ROOT / "data" / "processed" / "data_D_zero_filled_masked",
    "F": PROJECT_ROOT / "data" / "processed" / "data_F_diurnal_wind_uv",
    "E_dense": PROJECT_ROOT / "data" / "processed" / "KDD_Dense",
    "E_sparse": PROJECT_ROOT / "data" / "processed" / "KDD_Sparse",
}
VARIANT_CHANNELS = {
    "A": 7,
    "B": 7,
    "C": 7,
    "D": 7,
    "F": 11,
    "E_dense": 7,
    "E_sparse": 7,
}
VARIANT_STATION_COUNTS = {
    "A": 5,
    "B": 5,
    "C": 5,
    "D": 5,
    "F": 5,
    "E_dense": 34,
    "E_sparse": 5,
}
DATA_DIR = VARIANT_DATA_DIRS["A"]
DATA_E_DIR = "data_e"
DATA_E_BUILT_DIR = "data_e/built"
RESULTS_DIR_E = "results_data_e"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results_new"

N = 5
F = 7
T_IN = 24
T_OUT = 24
METEO_DIM = 2
SEED = 42
USE_WEATHER_LSTM = False
WEATHER_LOSS_WEIGHT = 1.0

GAT_HIDDEN = 16
GAT_OUT = 16
GAT_HEADS = 2
LSTM_HIDDEN = 32
GRU_HIDDEN = 64
DROPOUT = 0.1