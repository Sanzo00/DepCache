
## how to extract

> step1: 生成三元组

```bash
cd rag-cache/data/

# 测试
python extract_triplet.py --start 0 --end 2 --dataset rgb --model deepseek

# 多进程提取三元组
python extract_triplet.py --start 0 --end 2 --dataset rgb --model deepseek &
python extract_triplet.py --start 2 --end 4 --dataset rgb --model deepseek &

# 合并三元组文件
python  merge_question_triplets.py

# 删除三元组中的特殊符号，生成triplets文件
python filter_triplets.py --input rgb_triplets0-4.json --output ./triplets/rgb_triplets.json
```


> step2: 将提取三元组插入到数据库

```bash
cd rag-cache/database

# 创建数据库
python db-tool.py --dim 1024 --db rgb_test  --create kg

# ⚠️ 注意 --db 带上后缀 `_test`(数据库有重名，避免冲突)；
# ⚠️ proc建议为1，大于1插入太慢
python insert_triples.py --input ../data/triplets/rgb_triplets.json  --db rgb_test --proc 1

# 查看数据库
python db-tool.py --dim 1024 --db rgb_test --info kg
```
