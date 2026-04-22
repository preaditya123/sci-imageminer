"""
config.py — Sci-ImageMiner v3  (Qwen2.5-VL-7B-Instruct)
"""

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT   = "./dataset"
TRAIN_SPLIT    = "train"
DEV_SPLIT      = "dev"
TEST_SPLIT     = "test"
OUTPUT_DIR     = "./output/qwen25vl_lora"
SUBMISSION_DIR = "./submissions"

# ─── Model — Qwen2.5-VL-7B (stronger than Qwen2-VL-7B on scientific images) ──
MODEL_NAME     = "Qwen/Qwen2.5-VL-7B-Instruct"
USE_FLASH_ATTN = True
MIN_PIXELS     = 256  * 28 * 28
MAX_PIXELS     = 1280 * 28 * 28

# ─── LoRA ─────────────────────────────────────────────────────────────────────
LORA_RANK            = 64
LORA_ALPHA           = 128
LORA_DROPOUT         = 0.05
LORA_TARGET_MODULES  = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ─── Training ─────────────────────────────────────────────────────────────────
NUM_TRAIN_EPOCHS       = 10
PER_DEVICE_TRAIN_BATCH = 2
GRADIENT_ACCUMULATION  = 8       # effective batch = 16
LEARNING_RATE          = 2e-4
LR_SCHEDULER           = "cosine"
WARMUP_RATIO           = 0.05
MAX_SEQ_LEN            = 2048
WEIGHT_DECAY           = 0.01
MAX_GRAD_NORM          = 1.0
BF16                   = True
SAVE_STEPS             = 300
EVAL_STEPS             = 300
LOGGING_STEPS          = 10
DATALOADER_WORKERS     = 4
SEED                   = 42

# Class imbalance
USE_WEIGHTED_SAMPLING  = True
LABEL_SMOOTHING        = 0.05   # mild smoothing

# ─── Inference ────────────────────────────────────────────────────────────────
INFERENCE_BATCH_SIZE   = 4
MAX_NEW_TOKENS         = 32     # class names are short; keep generation fast

# ─── Prompt ───────────────────────────────────────────────────────────────────
# summarization leads — it often explicitly names the chart type.
# When summarization is empty (rare), the model classifies from image alone.
CLASSIFY_PROMPT_TEMPLATE = """\
You are classifying a scientific figure from an ALD/ALE research paper.
Sub-figure label: {label}

Figure description: {summarization}

Choose EXACTLY ONE class from the list below. Reply with the class name only — no explanation, no punctuation.

{class_list}"""
