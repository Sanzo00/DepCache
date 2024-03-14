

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
python python database-info.py
```

```latex
+----------+
| COUNT(*) |
+----------+
|   3711   |
+----------+
ResultSet(keys: ['Type', 'Name', 'Count'], values: ["Tag", "entity", 3855],["Edge", "relationship", 3711],["Space", "vertices", 3855],["Space", "edges", 3711])
+-------+--------------+-------+
|  Type |     Name     | Count |
+-------+--------------+-------+
|  Tag  |    entity    |  3855 |
|  Edge | relationship |  3711 |
| Space |   vertices   |  3855 |
| Space |    edges     |  3711 |
+-------+--------------+-------+
[WARNING] PyMilvus: 

=== stat of rgb                    ===

{'row_count': 500}
```


> processing dataset

Please be careful with the commands below, especially the "--process" parameter, as they will overwrite already processed data.


```bash
# check the progress of processing vector data
python run-process.py --start 0 --end 100 --data vector --proc 5

# check the progress of processing kg data
python run-process.py --start 0 --end 100 --data kg --proc 5

# process vector data
python run-process.py --start 0 --end 100 --data vector --proc 5 --process

# process kg data
python run-process.py --start 0 --end 100 --data kg --proc 5 --process
```

