

# 🔨Setup

```bash

# clone the repo
git clone git@github.com:Sanzo00/rag-cache.git

# create python envrioment
conda create --name rag-cache python=3.10.0 -y

conda activate rag-cache

# install python package
pip install -r requirements.txt

# setup enviroments
## export project_dir into PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/your/path/rag-cache
```

# VLLM-backend Setup

```bash
# checkout vllm-include branch
git checkout -b vllm-include origin/vllm-include

# clone the third_party repo
git submodule update --init --recursive

# install base python package
pip install -r requirements.txt

# install vllm from source
cd third_party/vllm
pip install -e .
```


# 💄Format Code

```
# execute the format script before commit the code. 
bash format.sh
```