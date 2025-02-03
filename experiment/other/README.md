> 1. RGB data summary

```bash
python summary-rgb.py
```

```
query_num: 300
positive_num: 3828
negative_num: 7813
all_doc_num: 11641
alpha: 10603735
word: 1842295
```


> 2. query similarity

```bash
python query-similary.py > ./log/query-similay-rgb.log
```

```
similary threshold: 0.0, cache_hit: 299, 0.997
similary threshold: 0.1, cache_hit: 299, 0.997
similary threshold: 0.2, cache_hit: 299, 0.997
similary threshold: 0.3, cache_hit: 299, 0.997
similary threshold: 0.4, cache_hit: 295, 0.983
similary threshold: 0.5, cache_hit: 267, 0.890
similary threshold: 0.6, cache_hit: 189, 0.630
similary threshold: 0.7, cache_hit: 112, 0.373
similary threshold: 0.8, cache_hit: 51, 0.170
similary threshold: 0.9, cache_hit: 13, 0.043
```


> cache experiment

```bash
# openai
python cache-rgb.py --db rgb --llm openai --mode kg_vector

# with cache, similarity threshold is 0.9
python cache-rgb.py --db rgb --llm openai --mode kg_vector --similar 0.9

# local llm, support llama2, llama2:13b, vicuna, vicuna:13b, mixtral:8x7b
python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.9

# with cache, similarity threshold is 0.9
python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.9
```
