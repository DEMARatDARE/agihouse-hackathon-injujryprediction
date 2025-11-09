#!/bin/bash
set -e

echo "=========================================="
echo "SVLM TRAINING - UNSLOTH GPU MODE"
echo "Source: boston-celtics-new-york-knicks-game-1/"
echo "Model: Qwen2-VL-2B-Instruct (Unsloth)"
echo "=========================================="

echo ""
echo "=== STEP 1: Process 10 Real Videos ==="
cd /home/ubuntu/environment
python process_real_videos.py

echo ""
echo "=== STEP 2: Validate Dataset ==="
wc -l injury_dataset_train.jsonl injury_dataset_eval.jsonl
ls real_game_frames/ | wc -l

echo ""
echo "=== STEP 3: Install Unsloth ==="
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" --quiet

echo ""
echo "=== STEP 4: Train with Unsloth (500 steps) ==="
cd /home/ubuntu/environment
python finetune_unsloth.py

echo ""
echo "=========================================="
echo "✓ TRAINING COMPLETE"
echo "=========================================="
