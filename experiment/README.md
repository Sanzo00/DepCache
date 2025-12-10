
# 📁 Datasets

All datasets we used:

| Datasets  | Question  | Type      | Entity  | Relationship  |
| --------- | --------- | --------- | ------- | ------------- |
| RGB       | 500       | Inference | 54,544  | 74,394        |
| Multihop  | 816       | Inference | 30,953  | 26,876        |
| Dragonball| 533       | Summary   | 5,978   | 6,716         |


we demonstrate the dataset construction process using RGB:

```bash
# Add the project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# craete a database
cd database
python db-tool.py  --db rgb  --create kg

# extract triplets
cd triplet
python -m extract_triplet.py --start 0 --end 300 --dataset rgb_en --backend openai
python filter_triplets.py --input rgb_en_triplets0-300.json --output ./triplets/rgb_en_triplets.json

# insert the triplets file into the database
cd database
python insert_triplets.py --input ../triplet/triplets/rgb_en_triplets.json  --db rgb --proc 1

# display database information
python db-tool.py --db rgb --info kg
```

# 🚀 Experiments

> Generate retrieval data

```bash
cd depattn
python graphrag.py --dataset rgb --db rgb --query_type "en" --device 1 --ent 10 --pruning 30
```


> Accuracy comparison of attention mechanisms

1. SelfAttn accuracy

    ```bash
    python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file ./log/rgb_en_ent10_pruning30.json --backend huggingface  --device 1 --num -1 --max_tokens 20

    python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file ./log/rgb_en_ent10_pruning30.json --backend huggingface  --device 2 --num -1 --max_tokens 20
    ```


2. DepAttn accuracy

    First, follow the instructions in [here](https://github.com/Sanzo00/DepCache/tree/main/depattn#dataprocess) to preprocess the data and fine-tune the LLaMA model. After obtaining the fine-tuned model checkpoint, run the following commands to generate results for accuracy evaluation:



    ```bash
    python generate.py --model_name your_llama_ft_model_path  --input_file ./log/rgb_en_ent10_pruning30.json  --device 0 --max_tokens 20

    python generate.py --model_name your_llama_ft_model_path  --input_file ./log/rgb_en_ent10_pruning30.json --device 1 --max_tokens 20

    ```



> TTFT comparison

```bash
python experiment/TTFT/run_ttft.py
```

> Throughput comparison

```bash
python experiment/Throughput/run_throughput.py
```



> Visualize attention matrices and redundant attention

```bash
python experiment/attention/attention.py
```


> GraphRAG retrieval patterns

```bash
python experiment/hot_retrieve/retrieve_entities.py --dataset rgb
```


> Cache hit rate comparison

```bash
python experiment/cache_replacement/cache_exp.py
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
