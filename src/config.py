"""Global configuration, paths, and constants for 3D Brain Tumor MRI Analysis."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
MSD_DIR = DATA_DIR / "Task01_BrainTumour"
IMAGES_DIR = MSD_DIR / "imagesTr"
LABELS_DIR = MSD_DIR / "labelsTr"
DATASET_JSON_PATH = MSD_DIR / "dataset.json"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.csv"
SPLITS_PATH = DATA_DIR / "splits.csv"

# Model checkpoints & outputs
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
INTERACTIVE_3D_DIR = OUTPUTS_DIR / "interactive_3d"
MESHES_STL_DIR = OUTPUTS_DIR / "meshes_stl"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# Thesis directories
THESIS_DIR = ROOT_DIR / "thesis"
TEMPLATE_DIR = THESIS_DIR / "template"
TEMPLATE_DOCX = TEMPLATE_DIR / "Tez_Sablonu_(2026).docx"
GUIDE_PDF = TEMPLATE_DIR / "Tez_Yazim_Kilavuzu_(2024)(1).pdf"

# Reproducibility & dataset split
SEED = 42
N_PATIENTS = 150
SPLIT_COUNTS = {"train": 105, "val": 20, "test": 25}

# MSD Task01_BrainTumour source
MSD_TAR_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
MSD_TAR_TOTAL_BYTES = 7608266240

# MRI modalities & labels
MODALITY_NAMES = ["FLAIR", "T1w", "T1ce", "T2w"]
RAW_LABELS = {
    0: "Background",
    1: "Edema",
    2: "NCR_NET",
    3: "Enhancing",
}
RAW_LABELS_TR = {
    0: "Arka Plan",
    1: "Peritümöral Ödem (ED)",
    2: "Nekrotik / Kontrast Tutmayan Çekirdek (NCR/NET)",
    3: "Kontrast Tutan Tümör (ET)",
}

# Hierarchical BraTS evaluation regions (channel indices)
REGION_NAMES = ["WT", "TC", "ET"]
REGION_LABELS_TR = {
    "WT": "Tüm Tümör (WT)",
    "TC": "Tümör Çekirdeği (TC)",
    "ET": "Kontrast Tutan Tümör (ET)",
}

# Preprocessing & spatial resolution (adjusted automatically if VRAM check requires)
TARGET_SHAPE = (128, 128, 128)
FOREGROUND_MARGIN = 4
CLIP_PERCENTILES = (0.5, 99.5)

# Training hyperparameters (optimized for RTX 3050 4 GB VRAM)
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 2
BASE_LR = 8e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
MAX_GRAD_NORM = 1.0
NUM_WORKERS = 0

# Model registry keys
MODEL_NAMES = ["unet3d", "attention_unet3d", "segresnet3d"]
MODEL_DISPLAY_NAMES = {
    "unet3d": "3B U-Net (Temel)",
    "attention_unet3d": "3B Attention U-Net",
    "segresnet3d": "3B SegResNet (Önerilen)",
    "ensemble_segresnet_attunet": "Topluluk (SegResNet + Att. U-Net)",
}
