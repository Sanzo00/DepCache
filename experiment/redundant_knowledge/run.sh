# python graphrag_redundant.py --pruning 20 > llama2:70b_20.log
# python graphrag_redundant.py --pruning 30 > llama2:70b_30.log
# python graphrag_redundant.py --pruning 40 > llama2:70b_40.log
# python graphrag_redundant.py --pruning 50 > llama2:70b_50.log
# python graphrag_redundant.py --pruning 60 > llama2:70b_60.log

# python graphrag_redundant.py --pruning 30 --dataset rgb --db kg --num 100
# python graphrag_redundant.py --pruning 30 --dataset multihop --db kg --num 100


# python graphrag_redundant.py --pruning 60 --dataset rgb --db kg --num 100
# python graphrag_redundant.py --pruning 60 --dataset multihop --db kg --num 100

# python graphrag_redundant.py --pruning 0 --limit 5 --entnum 15 --dataset multihop --db kg --generate llama3.1:70b
# python graphrag_redundant.py --pruning 0 --limit 5 --entnum 15 --dataset rgb --db kg --generate llama3.1:70b

# python graphrag_redundant.py --pruning 0 --limit 5 --entnum 20 --dataset multihop --db kg --generate llama3.1:70b
# python graphrag_redundant.py --pruning 0 --limit 5 --entnum 20 --dataset rgb --db kg --generate llama3.1:70b

# python graphrag_redundant.py --pruning 0 --limit 10 --entnum 20 --dataset rgb --db kg --generate llama3.1:70b
# python graphrag_redundant.py --pruning 0 --limit 10 --entnum 20 --dataset multihop --db kg --generate llama3.1:70b
