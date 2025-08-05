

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


# Contribution Guide

> Code Formatting with Pre-Commit

```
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
