#!/bin/bash
# run.sh — Sci-ImageMiner v3  (Qwen2.5-VL-7B-Instruct)
set -e

echo "============================================================"
echo "  Sci-ImageMiner v3  —  Qwen2.5-VL-7B-Instruct"
echo "============================================================"
START=$SECONDS

echo "[0/3] Installing dependencies..."
# pip install -q -r requirements.txt
# Qwen2.5-VL needs a recent transformers
# pip install -q "transformers>=4.49.0" "qwen-vl-utils>=0.0.10"
# pip install flash-attn --no-build-isolation -q || \
#   echo "  flash-attn skipped — using eager attention"

echo ""
echo "[1/3] Training  (Qwen2.5-VL-7B, LoRA r=64, 10 epochs, weighted sampling)..."
python train.py

echo ""
echo "[2/3] Generating TEST predictions → submissions/submission.zip"
python predict.py --checkpoint ./output/qwen25vl_lora/best --split test

echo ""
echo "[3/3] Dev accuracy check (submission.zip NOT touched)..."
python predict.py --checkpoint ./output/qwen25vl_lora/best --split dev

ELAPSED=$(( SECONDS - START ))
echo ""
echo "============================================================"
echo "  Done in $(( ELAPSED/60 ))m $(( ELAPSED%60 ))s"
echo "  Upload  submissions/submission.zip  to CodaBench"
echo "============================================================"
