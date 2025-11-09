#!/bin/bash
set -e

echo "=========================================="
echo "SVLM TRAINING - LLaVA on CPU"
echo "Source: boston-celtics-new-york-knicks-game-1/"
echo "Model: LLaVA-1.5-7B"
echo "=========================================="

echo ""
echo "=== STEP 1: Process 10 Real Videos ==="
cd /home/ubuntu/environment
python3 process_real_videos.py

echo ""
echo "=== STEP 2: Validate Dataset ==="
wc -l injury_dataset_train.jsonl injury_dataset_eval.jsonl
ls real_game_frames/ | wc -l

echo ""
echo "=== STEP 3: Train LLaVA (2 steps) ==="
cd /home/ubuntu/environment/FineTuning/HuggingFaceExample/01_finetuning/assets

# Disable Neuron to force CPU
unset NEURON_RT_ROOT_COMM_ID
unset NEURON_LIBRARY_PATH
export PJRT_DEVICE=CPU

python3 finetune_llava.py

echo ""
echo "=========================================="
echo "✓ TRAINING COMPLETE"
echo "=========================================="
