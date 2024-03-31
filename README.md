



# 🔨Setup

```bash
# create python envrioment
conda create --name rag-cache python=3.10.0 -y

conda activate rag-cache

# install python package
pip install -r requirements.txt

# setup enviroments
## export project_dir into PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/your/path/rag-cache
```



# 💄Format Code

```
# execute the format script before commit the code. 
bash format.sh
```