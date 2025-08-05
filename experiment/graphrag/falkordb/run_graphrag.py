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
            f"python graphrag_falkor.py --dataset {dataset} "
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
]
run_graphrag(
    dataset="rgb",
    db="rgb",
    device="2",
    query_types=rgb_query_types,
    ent=10,
    pruning=30,
)

#################### multihop
multihop_query_types = [
    "inference_query",
]
run_graphrag(
    dataset="multihop",
    db="multihop",
    device="2",
    query_types=multihop_query_types,
    ent=10,
    pruning=30,
)

#################### dragonball
dragonball_query_types = [
    "Summary Question",
    "Summarization Question",
]

run_graphrag(
    dataset="dragonball",
    db="dragonball",
    device="1",
    query_types=dragonball_query_types,
    ent=10,
    pruning=30,
)
