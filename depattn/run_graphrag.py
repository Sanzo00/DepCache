import os


def run_graphrag(
    dataset,
    db,
    device,
    query_types,
    ent=10,
    pruning=30,
):

    for query_type in query_types:
        command = (
            f"python graphrag.py --dataset {dataset} "
            f'--db {db} --query_type "{query_type}" '
            f"--device {device} --ent {ent} --pruning {pruning}"
        )
        print("Running:", command)
        os.system(command)


################### rgb
rgb_query_types = [
    "en",
    "en_fact",
    "en_int",
    "en_refine",
]
run_graphrag(
    dataset="rgb",
    db="rgb",
    device="1",
    query_types=rgb_query_types,
    ent=10,
    pruning=30,
)

#################### multihop
multihop_query_types = [
    "inference_query",
    "temporal_query",
    "comparison_query",
    "null_query",
]
run_graphrag(
    dataset="multihop",
    db="multihop",
    device="1",
    query_types=multihop_query_types,
    ent=10,
    pruning=30,
)

#################### dragonball
dragonball_query_types = [
    # "Factual Question",
    # "Multi-hop Reasoning Question",
    "Summary Question",
    "Summarization Question",
    # "Irrelevant Unsolvable Question",
    # "Multi-document Information Integration Question",
    # "Multi-document Comparison Question",
    # "Multi-document Time Sequence Question",
]

run_graphrag(
    dataset="dragonball",
    db="dragonball",
    device="1",
    query_types=dragonball_query_types,
    ent=10,
    pruning=30,
)
