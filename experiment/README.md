
# 📁 Datasets

All datasets we used:

| Datasets  | Question  | Type      | Entity  | Relationship  |
| --------- | --------- | --------- | ------- | ------------- |
| RGB       | 500       | Inference | 54,544  | 74,394        |
| Multihop  | 816       | Inference | 30,953  | 26,876        |
| Dragonball| 533       | Summary   | 5,978   | 6,716         |


we demonstrate the dataset construction process using RGB:

```bash
# craete a database
python database/db-tool.py --dim 1024 --db rgb  --create kg

# extract triplets
cd triplet
python extract_triplet.py --start 0 --end 100 --dataset rgb --backend gpt-4o
python filter_triplets.py --input rgb_triplets0-100.json --output triplet/triplets/rgb_triplets.json

# insert the triplets file into the database
python database/insert_triples.py --input triplet/triplets/rgb_triplets.json  --db rgb --proc 1

# display database information
python db-tool.py --dim 1024 --db rgb --info kg
```

# 🚀 Experiments


> Generate retrieval data

```bash
Running: python graphrag.py --dataset rgb --db rgb --query_type "en" --device 1 --ent 10 --pruning 30
```


> Visualize attention matrices and redundant attention

```bash
python experiment/attention/attention.py
```


> GraphRAG retrieval patterns

```bash
python experiment/hot_retrieve/retrieve_entities.py --dataset rgb
```



> TTFT comparison

```bash
python experiment/TTFT/run_ttft.py
```

> Throughput comparison

```bash
python experiment/Throughput/run_throughput.py
```


> Cache hit rate comparison

```bash
python experiment/cache_replacement/cache_exp.py
```

> Accuracy comparison of attention mechanisms

```bash
# SelfAttn accuracy
python depattn/run_baseline.py

# DepAttn accuracy
python depattn/run_generate.py
```


>  Comparison with GraphRAG baselines

```bash
# TTFT
python experiment/TTFT/run_ttft.py                          # DepCache
python experiment/graphrag/falkordb/run_ttft.py             # FKGraphRAG
python experiment/graphrag/msgraphrag/run_ttft.py           # MSGraphRAG

# Accuracy
python depattn/run_generate.py                              # DepCache
python experiment/graphrag/falkordb/run_acc.py              # FKGraphRAG
python experiment/graphrag/msgraphrag/run_acc.py            # MSGraphRAG
```


>  Comparison with Sparse Attention Methods


```bash
# TTFT
python experiment/TTFT/run_ttft.py                          # DepCache
python experiment/sparse_attn/streaming-llm/run_ttft.py     # StreamingLLM
bash experiment/sparse_attn/pqcache/run_llama_ttft.sh       # PQCache (LLaMA)
bash experiment/sparse_attn/pqcache/run_mistral_ttft.sh     # PQCache (Mistral)

# Accuracy
python depattn/run_generate.py                              # DepCache
python experiment/sparse_attn/streaming-llm/run_acc.py      # StreamingLLM
bash experiment/sparse_attn/pqcache/run_llama_acc.sh        # PQCache (LLaMA)
bash experiment/sparse_attn/pqcache/run_mistral_acc.sh      # PQCache (Mistral)
```
