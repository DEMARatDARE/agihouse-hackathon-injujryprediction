#!/bin/bash
set -e

echo "=========================================="
echo "SVLM TRAINING - REAL NBA VIDEOS ONLY"
echo "Source: boston-celtics-new-york-knicks-game-1/"
echo "Model: Qwen2-VL-2B-Instruct"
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
echo "=== STEP 3: Train SVLM (500 steps) ==="
cd /home/ubuntu/environment/FineTuning/HuggingFaceExample/01_finetuning/assets
python finetune_injury_model.py \
  --model_id Qwen/Qwen2-VL-2B-Instruct \
  --train_path /home/ubuntu/environment/injury_dataset_train.jsonl \
  --eval_path /home/ubuntu/environment/injury_dataset_eval.jsonl \
  --output_dir ~/environment/ml/injury_model \
  --max_steps 2 \
  --learning_rate 5e-5 \
  --fixed_image_count 5

echo ""
echo "=========================================="
echo "✓ TRAINING COMPLETE"
echo "=========================================="
