## DataProcess


1. 首先，把hdd2中数据目录，链接到depattn目录下

```bash
cd rag-cache/depattn

ln -s /home/hdd2/dataset/block-attn/datahub datahub
ln -s /home/hdd2/dataset/block-attn/cache cache
ln -s /home/hdd2/dataset/block-attn/model model
```

2. prepare training data

- extract the triplets follw the instruction in triplet/README.md

- insert the triplet into the database follow the instruction in the database/README.md



- 生成GraphRAG的检索数据
    ```bash
    python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 0 --end 5000 --device 0 &
    python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 5000 --end 10000 --device 1 &

    # 合并检索结果
    python merge_data.py
    ```

- generate the ground-truth

    ```bash
    python gen_train_data.py --model gpt --pruning 30 --dataset dep --start 0 --end 100 &
    python gen_train_data.py --model gpt --pruning 30 --dataset dep --start 100 --end 200 &

    # Merge generated data files
    python merge_data.py

    # Split the data into 'known' and 'unknown' subsets
    python unknown_data.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000

    # Convert GPT-generated responses into instruction templates for other models
    python convert_prompt.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000_known
    ```


## Training

```bash
bash train_scripts/dep_llama3.sh >> llama3.log
bash train_scripts/dep_mistral.sh >> mistral.log
```

Config Descriptions:

- `PROJECT_DIR`: Absolute path of the `depattn` directory
- `DS_CONFIG`: Path to the DeepSpeed config file, specifying training strategy and resource management.
- `MODEL_NAME`: Path to the pretrained model to be fine-tuned.
- `MODEL_LOG_NAME`: Identifier for logging and checkpoint naming.
- `TRAIN_FP`: Path to the training data file containing input samples.
- `EVAL_FP`: Path to the evaluation data file for validation during training.
- `SAVE_DIR`: Directory to save trained model checkpoints.


## Inference

1. Use `dep_generate.py` to obtain the generated results according to the `Dependency-Attention` method.

```bash
python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-20_17-49-45/checkpoint-128 --input_file 之前对应生成的路径如cache/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0


--model_name： 微调的模型路径
--input_file: 测试数据集
--device： 设置推理的显卡（0，1，2，3），可以同时跑多个

# 已微调的模型
# Llama-3-8B, num_samples=4110, bs=32 (目前微调效果最好的版本)
./model/Meta-Llama-3-8B-Instruct-2024-11-20_17-49-45/checkpoint-128
# Llama-3-8B, num_samples=3426, bs=32
./model/Meta-Llama-3-8B-Instruct-2024-11-20_11-06-10/checkpoint-107
# Llama-3-8B, num_samples=1425, bs=32
./model/Meta-Llama-3-8B-Instruct-2024-11-19_18-25-10/checkpoint-44
# Llama-3-8B, num_samples=2000, bs=32 (with `Insufficient Information`)
./model/Meta-Llama-3-8B-Instruct-2024-11-19_15-14-50/checkpoint-62
# Llama-3-8B, num_samples=1000, bs=32 (with `Insufficient Information`)
./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31
```
