PROJECT_DIR="$HOME/rag-cache/depattn"

DS_CONFIG="${PROJECT_DIR}/configs/deepspeed_stage3.json"


MODEL_NAME="/home/hdd/model/Qwen2-7B-Instruct"
MODEL_LOG_NAME="Qwen2-7B-Instruct"


TRAIN_FP="./cache/gpt/dep_ent10_pruning30_gpt.json0-10000_known_qwen"
EVAL_FP="./cache/gpt/dep_ent10_pruning30_gpt.json0-10000_known_qwen"


SAVE_DIR="model/"

# --eval_steps 5 \
# --logging_steps=1 \
# --save_steps 15 \
# --save_total_limit 3 \

deepspeed --include localhost:0,1,2,3 --master_port=29507 trainer_new.py \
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
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --max_grad_norm 1.0 \
  --weight_decay 0.0 \
  --lr_scheduler_type "constant_with_warmup" \
  --evaluation_strategy "steps" \
  --optim "adamw_torch" \
  --eval_steps 400 \
  --warmup_steps 50 \
  --logging_steps 1 \
  --num_train_epochs 1 \
  --bf16 \
  --gradient_checkpointing \
  --output_dir $SAVE_DIR \
  --logging_dir $SAVE_DIR \
  --deepspeed $DS_CONFIG
