

# 🔨Setup

```bash
# clone the repo
git clone git@github.com:Sanzo00/rag-cache.git

cd rag-cache

# create python envrioment
conda create --name rag-cache python=3.10.16 -y

# activate environment
conda activate rag-cache

# install python package
pip install -r requirements.txt

# setup enviroments
## export project_dir into PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/your/path/rag-cache
```

# 📊 LLM inference serving backend (Optional)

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

# install vllm from source
cd third_party/sglang
pip install sgl-kernel --force-reinstall --no-deps
pip install -e "python[all]" --find-links https://flashinfer.ai/whl/cu124/torch2.4/flashinfer/
```



## VLLM backend setup

```bash
# checkout vllm-include branch
# git checkout -b vllm-include origin/vllm-include

# clone the third_party vllm repo
git submodule update --init --recursive third_party/vllm

# install base python package
pip install -r requirements.txt

# install vllm from source
cd third_party/vllm
pip install -e .
```


# Contribution Guide

> Code Formatting with Pre-Commit

```
# Enter the project root directory
cd rag-cache

# install pre-commit tool
pip3 install pre-commit
pre-commit install

# run all configured checks
pre-commit run --all-files
```

- Make sure your code passes all checks before creating a Pull Request.
- **Do not commit directly to the `main` branch.** Always create a new branch (e.g., feature/my-new-feature), push your changes, and open a PR from that branch.
