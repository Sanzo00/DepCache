



# setup

```bash
# install python package
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113

# setup enviroments
## export project_dir into PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/your/path/rag-cache
```



# format code

```
# execute the format script before commit the code. 
bash format.sh
```