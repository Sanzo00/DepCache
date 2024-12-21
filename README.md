

# 🔨Setup

```bash

# clone the repo
git clone git@github.com:Sanzo00/rag-cache.git

# create python envrioment
conda create --name rag-cache python=3.10.16 -y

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
# git checkout -b vllm-include origin/vllm-include

# set the environment variables of CUDA
export CUDA_HOME=/usr/local/cuda-12.4 # change to your path
export PATH="${CUDA_HOME}/bin:$PATH"
export CUDACXX=${CUDA_HOME}/bin/nvcc
export CUDA_TOOLKIT_ROOT_DIR=${CUDA_HOME}
export LD_LIBRARY_PATH="${CUDA_HOME}/extras/CUPTI/lib64:$LD_LIBRARY_PATH"
export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CFLAGS="-I$CUDA_HOME/include $CFLAGS"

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