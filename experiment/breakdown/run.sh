# python rag.py --pruning 0 --limit 5 --entnum 10  --db kg --generate llama3.1:70b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 10 --entnum 10  --db kg --generate llama3.1:70b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 10 --entnum 20  --db kg --generate llama3.1:70b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 5 --entnum 20  --db kg --generate llama3.1:70b --dataset rgb --num 50


# python rag.py --pruning 0 --limit 5 --entnum 10  --db kg --generate llama3.1:70b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 10 --entnum 10  --db kg --generate llama3.1:70b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 10 --entnum 20  --db kg --generate llama3.1:70b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 5 --entnum 20  --db kg --generate llama3.1:70b --dataset multihop --num 50


# python rag.py --pruning 0 --limit 5 --entnum 10  --db kg --generate llama3.1:8b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 10 --entnum 10  --db kg --generate llama3.1:8b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 10 --entnum 20  --db kg --generate llama3.1:8b --dataset rgb --num 50
# python rag.py --pruning 0 --limit 5 --entnum 20  --db kg --generate llama3.1:8b --dataset rgb --num 50


# python rag.py --pruning 0 --limit 5 --entnum 10  --db kg --generate llama3.1:8b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 10 --entnum 10  --db kg --generate llama3.1:8b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 10 --entnum 20  --db kg --generate llama3.1:8b --dataset multihop --num 50
# python rag.py --pruning 0 --limit 5 --entnum 20  --db kg --generate llama3.1:8b --dataset multihop --num 50


# import os

# def run_rag_experiments(generate_model, dataset, limit_values, entnum_values):
#     for limit in limit_values:
#         for entnum in entnum_values:
#             command = f"python rag.py --pruning 0 --limit {limit} --entnum {entnum} --db kg --generate {generate_model} --dataset {dataset} --num 50"
#             print(f"Running: {command}")
#             os.system(command)

# # 定义需要运行的模型和数据集
# llama_70b = "llama3.1:70b"
# llama_8b = "llama3.1:8b"
# rgb_dataset = "rgb"
# multihop_dataset = "multihop"

# # 定义要使用的 limit 和 entnum 值
# limit_values = [5, 10]
# entnum_values = [10, 20]

# # 运行实验
# run_rag_experiments(llama_70b, rgb_dataset, limit_values, entnum_values)
# run_rag_experiments(llama_70b, multihop_dataset, limit_values, entnum_values)
# run_rag_experiments(llama_8b, rgb_dataset, limit_values, entnum_values)
# run_rag_experiments(llama_8b, multihop_dataset, limit_values, entnum_values)
