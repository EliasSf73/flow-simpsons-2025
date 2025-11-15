#!/usr/bin/env bash

SESSION_NAME="flow-training"
SAVE_DIR="./results/flow_$(date +%m-%d-%H%M%S)"
DEVICE="cuda"
BATCH_SIZE=48
NUM_ITERS=100000
LR=2e-5
LOG_INT=10
SAVE_INT=500

COMMAND=(
  python3 train.py
  --method flow
  --batch_size "${BATCH_SIZE}"
  --num_iterations "${NUM_ITERS}"
  --lr "${LR}"
  --max_checkpoints 5
  --device "${DEVICE}"
  --save_dir "${SAVE_DIR}"
  --log_interval "${LOG_INT}"
  --save_interval "${SAVE_INT}"
  --time_weighting
)

# Check if tmux is installed
if ! command -v tmux &> /dev/null
then
    echo "tmux not found, running script directly."
    "${COMMAND[@]}"
    exit
fi

# Create a new tmux session and run the command
tmux new-session -d -s "${SESSION_NAME}" "${COMMAND[*]}"

echo "Training started in tmux session '${SESSION_NAME}'"
echo "To attach to the session, run: tmux attach -t flow-training"