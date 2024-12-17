PROJECT_DIR="$HOME/rag-cache/Block-Attention"

DS_CONFIG="${PROJECT_DIR}/configs/deepspeed_stage3.json"

# Llama-3-8B-Instruct
MODEL_NAME="/home/hdd/model/Meta-Llama-3-8B-Instruct"
MODEL_LOG_NAME="Meta-Llama-3-8B-Instruct"

# # Llama-3-8B
# MODEL_NAME="/home/hdd/model/Meta-Llama-3-8B"
# MODEL_LOG_NAME="Meta-Llama-3-8B"

# TRAIN_FP="./cache/rgb/train.json"
# EVAL_FP="./cache/rgb/train.json"

# TRAIN_FP="./cache/Meta-Llama-3-8B-Instruct/tqa_ent10_pruning6000_gpt.json_0-6000"
# EVAL_FP="./cache/Meta-Llama-3-8B-Instruct/tqa_ent10_pruning6000_gpt.json_0-6000"

TRAIN_FP="./cache/Meta-Llama-3-8B-Instruct/tqa_ent10_pruning6000_gpt.json_0-6000_known"
EVAL_FP="./cache/Meta-Llama-3-8B-Instruct/tqa_ent10_pruning6000_gpt.json_0-6000_known"


SAVE_DIR="model/"

# --eval_steps 5 \
# --logging_steps=1 \
# --save_steps 15 \
# --save_total_limit 3 \


deepspeed  --include localhost:1,2 trainer.py \
  --model_name $MODEL_NAME \
  --model_log_name $MODEL_LOG_NAME \
  --train_fp $TRAIN_FP \
  --eval_fp $EVAL_FP \
  --train_method "dep" \
  --max_length 102400 \
  --train_prompt \
  --dataloader_num_workers 1 \
  --dataloader_prefetch_factor 32 \
  --do_train \
  --do_eval \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --learning_rate 2e-5 \
  --max_grad_norm 1.0 \
  --weight_decay 0.0 \
  --lr_scheduler_type "constant_with_warmup" \
  --evaluation_strategy "steps" \
  --optim "adamw_torch" \
  --eval_steps 200 \
  --warmup_steps 20 \
  --logging_steps=1 \
  --num_train_epochs 1 \
  --bf16 \
  --gradient_checkpointing \
  --output_dir $SAVE_DIR \
  --logging_dir $SAVE_DIR \
  --deepspeed $DS_CONFIG