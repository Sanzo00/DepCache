PROJECT_DIR="$HOME/rag-cache/Block-Attention"

DS_CONFIG="${PROJECT_DIR}/configs/deepspeed_stage2.json"


MODEL_NAME="/home/hdd/model/Meta-Llama-3-8B"
TRAIN_FP="./log/rgb_ent10_limit10.json"
EVAL_FP="./log/rgb_ent10_limit10.json"
SAVE_DIR="model/"



deepspeed --num_gpus 1 trainer.py \
  --model_name $MODEL_NAME \
  --train_fp $TRAIN_FP \
  --eval_fp $EVAL_FP \
  --train_method "dep" \
  --train_prompt \
  --dataloader_num_workers 1 \
  --dataloader_prefetch_factor 2 \
  --do_train \
  --do_eval \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-5 \
  --max_grad_norm 1.0 \
  --weight_decay 0.0 \
  --lr_scheduler_type "constant_with_warmup" \
  --evaluation_strategy "steps" \
  --optim "adamw_torch" \
  --eval_steps 10 \
  --save_steps 10 \
  --warmup_steps 10 \
  --num_train_epochs 1 \
  --bf16 \
  --gradient_checkpointing \
  --output_dir $SAVE_DIR \
  --logging_dir $SAVE_DIR \
  --deepspeed $DS_CONFIG