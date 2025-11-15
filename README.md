

# 🔨Setup

```bash
# clone the repo
git clone git@github.com:Sanzo00/DepCache.git

cd DepCache

# create python envrioment
conda create --name depcache python=3.10.0 -y

# activate environment
conda activate depcache

# install python package
pip install -r requirements.txt

# setup enviroments
## append the current project path to the PYTHONPATH
echo 'export PYTHONPATH=$PYTHONPATH:'"$(pwd)" >> ~/.zshrc
```

# 📊 LLM inference serving backend

```bash
# check if CUDA is correctly installed
nvcc --version

# set the environment variables of CUDA
export CUDA_HOME=/usr/local/cuda-12.4 # change to your path
export PATH="${CUDA_HOME}/bin:$PATH"
export CUDACXX=${CUDA_HOME}/bin/nvcc
export CUDA_TOOLKIT_ROOT_DIR=${CUDA_HOME}
export LD_LIBRARY_PATH="${CUDA_HOME}/extras/CUPTI/lib64:$LD_LIBRARY_PATH"
export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CFLAGS="-I$CUDA_HOME/include $CFLAGS"
```

## SGLang backend setup

```bash
# clone the third_party sglang repo
git submodule update --init --recursive third_party/sglang

# install sglang from source
cd third_party/sglang
pip install sgl-kernel --force-reinstall --no-deps
pip install -e "python[all]" --find-links https://flashinfer.ai/whl/cu124/torch2.4/flashinfer/
```



# 🗄️ Database

We use [Milvus](https://github.com/milvus-io/milvus) as the default vector database and [NebulaGraph](https://github.com/vesoft-inc/nebula) as the default graph database.


Use the following commands to install and configure the databases:

```bash
# install and configure Milvus
bash setup/milvus-install.sh

# install and configure NebulaGraph
bash setup/nebula-install.sh
```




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
python depattn/run_graphrag.py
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



# Contribution Guide

> Code Formatting with Pre-Commit

```bash
# Enter the project root directory
cd DepCache

# install pre-commit tool
pip3 install pre-commit
pre-commit install

# run all configured checks
pre-commit run --all-files
```

- Make sure your code passes all checks before creating a Pull Request.
- **Do not commit directly to the `main` branch.** Always create a new branch (e.g., feature/my-new-feature), push your changes, and open a PR from that branch.
