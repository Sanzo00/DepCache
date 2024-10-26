## database tool

> database info

```bash
# kg database info
python db-tool.py --dim 1024 --db test --info kg

# vector database info
python db-tool.py --dim 1024 --db test --info vector

# both kg and vector database info
python db-tool.py --dim 1024 --db test --info all
```

```bash
++----------+
| COUNT(*) |
+----------+
|   334    |
+----------+
ResultSet(keys: ['Type', 'Name', 'Count'], values: ["Tag", "entity", 352],["Edge", "relationship", 334],["Space", "vertices", 352],["Space", "edges", 334])
+-------+--------------+-------+
|  Type |     Name     | Count |
+-------+--------------+-------+
|  Tag  |    entity    |  352  |
|  Edge | relationship |  334  |
| Space |   vertices   |  352  |
| Space |    edges     |  334  |
+-------+--------------+-------+
[WARNING] PyMilvus: 

=== stat of test                   ===

{'row_count': 0}
```

> clear database

```bash
# clear kg database
python db-tool.py --dim 1024 --db test --clear kg

# clear vector database
python db-tool.py --dim 1024 --db test --clear vector

# clear both kg and vector database
python db-tool.py --dim 1024 --db test --clear all
```


> delete database

```bash
# delete kg database
python db-tool.py --dim 1024 --db test --delete kg

# delete vector database
python db-tool.py --dim 1024 --db test --delete vector

# delete both kg and vector database
python db-tool.py --dim 1024 --db test --delete all
```


> save kg triplets

```bash
 python db-tool.py --dim 1024 --db test --save_kg triplets
```


## RGB dataset


> download dataset from RGB

```bash
curl -o ./database/data/en.json https://raw.githubusercontent.com/chen700564/RGB/master/data/en.json
```


> read en.json

```bash
python ./database/test_generate_similar_query.py
```



> processing dataset

Please be careful with the commands below, especially the "--process" parameter, as they will overwrite already processed data.


```bash
# check the progress of processing data
python run-process.py --start 0 --end 100 --data kg --proc 5
python run-process.py --start 0 --end 100 --data vector --proc 5

# start processing data
python run-process.py --start 0 --end 100 --data kg --proc 5 --process
python run-process.py --start 0 --end 100 --data vector --proc 5 --process

# retry failed process
python run-process.py --start 0 --end 100 --data kg --proc 5 --retry
python run-process.py --start 0 --end 100 --data vector --proc 5 --retry
```

## insert triplet in nebulagraph

use `webqsp` dataset as an example.

```bash

# 0. setup
# https://docs.nebula-graph.io/3.4.0/nebula-importer/use-importer/


# 1. first create a new graph database
python db-tool.py --dim 1024 --db webqsp  --create kg


# 2. convert exist triplet to csv format
python data/triplet_csv.py --data webqsp

# 3. use nebula-importer to insert triplet
./nebula-importer-linux-amd64-v3.4.0 --config nebula_import.yaml 




```

1. create a new graph db
2. 