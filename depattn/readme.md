## DataProcess


1. 首先，把hdd2中数据目录，链接到depattn目录下

```bash
cd rag-cache/depattn

ln -s /home/hdd2/dataset/block-attn/datahub datahub
ln -s /home/hdd2/dataset/block-attn/cache cache
ln -s /home/hdd2/dataset/block-attn/model model
```

2. 生成GraphRAG的检索数据

```bash
python graphrag.py --dataset tqa --ent 10 --pruning 10 --num 1000
python graphrag.py --dataset tqa --ent 10 --pruning 20 --num 1000
python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 1000
```

3. 使用gpt生成正确答案 (训练数据集)

```bash
# --model根据模型生成对应的指令提示词（Llama， Mistral）
python generate_data.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --pruning 30  --dataset tqa

python generate_data.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --pruning 30  --dataset rgb
```

4. 去除unknow回答 (Insufficient Information)
```bash
python unknow_data.py --model /home/hdd/model/Meta-Llama-3-8B-nstruct --dataset rgb 
```

## Training


```bash
bash train_scripts/dep_llama3-instruct.sh
```


- `PROJECT_DIR`: Absolute path of the `depattn` project
- `TRAIN_FP`: Training data file, for example `./cache/tqa/all.json`
- `EVAL_FP`: Test data file, with the same format as `TRAIN_FP`
- `SAVE_DIR`: Model saving path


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

