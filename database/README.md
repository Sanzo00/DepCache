

> download dataset from RGB

```bash
curl -o ./database/data/en.json https://raw.githubusercontent.com/chen700564/RGB/master/data/en.json
```


> read en.json

```bash
python ./database/test_generate_similar_query.py
```



> database info

```bash
python database-info.py --db test --dim 1024
```

```bash
+----------+
| COUNT(*) |
+----------+
|  88741   |
+----------+
ResultSet(keys: ['Type', 'Name', 'Count'], values: ["Tag", "entity", 68258],["Edge", "relationship", 88741],["Space", "vertices", 68258],["Space", "edges", 88741])
+-------+--------------+-------+
|  Type |     Name     | Count |
+-------+--------------+-------+
|  Tag  |    entity    | 68258 |
|  Edge | relationship | 88741 |
| Space |   vertices   | 68258 |
| Space |    edges     | 88741 |
+-------+--------------+-------+
[WARNING] PyMilvus: 

=== stat of rgb                    ===

{'row_count': 11641}

=== all collections name           ===

['vector_cache', 'kg_cache', 'rgb']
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

