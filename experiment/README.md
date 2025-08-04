## 📁 Datasets

All datasets we used:

| Datasets  | Question  | Type      | Entity  | Relationship  |
| --------- | --------- | --------- | ------- | ------------- |
| RGB       | 500       | Inference | 54,544  | 74,394        |
| Multihop  | 816       | Inference | 30,953  | 26,876        |
| Dragonball| 533       | Summary   | 5,978   | 6,716         |


we demonstrate the dataset construction process using RGB:

```bash
# craete a database
cd DepCache/database
python db-tool.py --dim 1024 --db rgb  --create kg

# extract triplets
cd ..
cd triplet
python extract_triplet.py --start 0 --end 5 --dataset rgb_en_int --backend deepseek &

# remove special characters from the triples and generate the triplets file
python filter_triplets.py --input rgb_refine_triplets0-5.json --output ./triplets/rgb_triplets.json

# insert the triplets file into the database
cd ..
cd database
python insert_triples.py --input ../triplet/triplets/rgb_triplets.json  --db rgb_test --proc 1 

# display database information
python db-tool.py --dim 1024 --db rgb --info kg 
```

## 🚀 Experiments

Before proceeding with the experiments, you need to generate retrieval datas for following experiments. Once the data is ready, make sure to replace the data path in the script below with your own.

```bash
cd depattn
python run_graphrag.py
```

# vLLM, SGLang and DepCache TTFT experiments

```bash
python ./TTFT/run_ttft.py
```

#  Throughput experiments

```bash
python ./TTFT/run_throughput.py
```

# Accuracy of different attention experiments

```bash
# SelfAttn accuracy
python /home/yangxb/DepCache/depattn/run_baseline.py

# DepAttn accuracy
python /home/yangxb/DepCache/depattn/run_generate.py
```


#  DepCache and GraphRAG baselines experiments

```bash
# DepCache TTFT
python ./TTFT/run_ttft.py

# FKRraphRAG TTFT
python ./falkordb/run_ttft.py

# DepCache accuracy
python /home/yangxb/DepCache/depattn/run_generate.py

# FKRraphRAG accuracy
python ./falkordb/run_acc.py
```


# DepCache and sparse attention baselines experiments

```bash
# DepCache TTFT
python ./TTFT/run_ttft.py

# StreamingLLM TTFT
python ./sparse_attn/streaming-llm/run_ttft.py

# PQCache TTFT
bash run_llama_ttft.sh
bash run_mistral_ttft.sh

# DepCache accuracy
python /home/yangxb/DepCache/depattn/run_generate.py

# StreamingLLM accuracy
python ./sparse_attn/streaming-llm/run_acc.py

# PQCache accuracy
bash run_llama_acc.sh
bash run_mistral_acc.sh
```
