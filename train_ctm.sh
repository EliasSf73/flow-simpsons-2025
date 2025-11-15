!/usr/bin/env bash


SAVE_DIR="./results/ctm_warm_$(date +%m-%d-%H%M%S)"
DEVICE="cuda"
BATCH_SIZE=32
NUM_ITERS=20000
LR=1e-4
LOG_INT=100
SAVE_INT=1000

# warm-start from an existing checkpoint (e.g., FLOW → CTM)
INIT_FROM_CKPT="./results/flow_11-13-085726/checkpoint_iter_66000.pt"
INIT_CONFIG_PATH="./results/flow_11-13-085726/model_config.json"

# Build optional init args array
EXTRA_INIT_ARGS=()
if [ -n "$INIT_FROM_CKPT" ]; then
  EXTRA_INIT_ARGS+=(--init_from_ckpt "$INIT_FROM_CKPT")
  if [ -n "$INIT_CONFIG_PATH" ]; then
    EXTRA_INIT_ARGS+=(--init_config_path "$INIT_CONFIG_PATH")
  fi
fi

python3 train.py \
  --method ctm \
  --batch_size ${BATCH_SIZE} \
  --num_iterations ${NUM_ITERS} \
  --lr ${LR} \
  --device ${DEVICE} \
  --save_dir ${SAVE_DIR} \
  --log_interval ${LOG_INT} \
  --save_interval ${SAVE_INT} \
  --sigma_min 0.002 \
  --sigma_max 80.0 \
  --sigma_data 0.5 \
  --rho 7.0 \
  --ema_decay 0.9995 \
  "${EXTRA_INIT_ARGS[@]}"