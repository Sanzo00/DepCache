## DataProcess


首先，把hdd2中的目录，链接到Block-Attention目录下

```bash
cd rag-cache/Block-Attention

ln -s /home/hdd2/dataset/block-attn/datahub datahub
ln -s /home/hdd2/dataset/block-attn/cache cache
ln -s /home/hdd2/dataset/block-attn/model model
```


## Training

bash train_scripts/dep_llama3-instruct.sh


- `PROJECT_DIR`: Absolute path of the `Block-Attention` project
- `TRAIN_FP`: Training data file, for example `./cache/tqa/all.json`
- `EVAL_FP`: Test data file, with the same format as `TRAIN_FP`
- `SAVE_DIR`: Model saving path


## Inference

1. Use `dep_generate.py` to obtain the generated results according to the `Dependency-Attention` method.

```bash
python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-20_17-49-45/checkpoint-128 --input_file cache/rgb/all.json --device 0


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

