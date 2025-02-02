## DataProcess


1. 首先，把hdd2中数据目录，链接到depattn目录下

```bash
cd rag-cache/depattn

ln -s /home/hdd2/dataset/block-attn/datahub datahub
ln -s /home/hdd2/dataset/block-attn/cache cache
ln -s /home/hdd2/dataset/block-attn/model model
```


2. 构建kg

> 使用gpt提取三元组

```bash
cd rag-cache/data/

# 多进程提取三元组
python extract_triplet.py --start 0 --end 100 &
python extract_triplet.py --start 100 --end 200 &
python extract_triplet.py --start 200 --end 300 &

# 合并三元组文件
python  merge_question_triplets.py

# 删除三元组中的特殊符号，生成triplets文件
python filter_triplets.py --input tqa_2wiki_triplets0-10000.json --output ./triplets/dep_triplets.json

# 插入数据库中 (method1: 单线程插入)
python insert_triples.py --data tqa  --db tqa --proc 1 

# 插入数据库（method：使用nebulagraph loader）
## 将triplets转为csv格式
python triplet_csv.py --data dep

## 使用nebula-importer插入triplets
./nebula-importer-linux-amd64-v3.4.0 --config nebula_import.yaml 

# 删除entities文件
rm rag-cache/data/dep_entities.json
```



3. 生成GraphRAG的检索数据

```bash
cd rag-cache/depattn/

python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 6000 --end 7000 --device 0 &
python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 7000 --end 8000 --device 1 &
python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 8000 --end 9000 --device 2 &
python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 9000 --end 10000 --device 3 &

# 合并检索结果
python merge_question_sample.py 
```

4. 构造训练数据集

```bash
cd rag-cache/depattn/

# 使用gpt生成正确答案
python generate_data.py --model gpt --pruning 30 --dataset dep --start 0 --end 100 &
python generate_data.py --model gpt --pruning 30 --dataset dep --start 100 --end 200 &
python generate_data.py --model gpt --pruning 30 --dataset dep --start 200 --end 300 &

# 合并检索结果
python merge_question_sample.py 

# 划分为known和unknow
python unknown_data.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000


# 将gpt的回答结果，转换为其他模型的指令模版
python convert_prompt.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000_known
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

