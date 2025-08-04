# from utils.base import print_text
import argparse

from tqdm import tqdm

from data.dragonball import get_dragonball_info
from data.multihop import get_multihop_info
from data.rgb import get_rgb_info
from data.tqa import get_tqa_info
from database.entitiesdb import EntitiesDB
from experiment.falkordb.falkor import Falkor
from utils import create_dir, file_exist, read_json, save_to_json  # noqa
from utils.base import print_text
from utils.pruning import Pruning
import json

def retrieve(
    question,
    db: Falkor,
    entities_db: EntitiesDB,
    prunner: Pruning,
    limit=30,
    pruning=30,
    depth=2,
    entnum=10,
):

    # retrieve_extract_entities
    q_embeddings = entities_db.get_embedding(question)
    ids, distances = entities_db.search(q_embeddings, limit=entnum)
    # print(f'question: {question}')
    # print(f'ids: {ids}')
    # print(f'distances: {distances}')
    similary_entities = [entities_db.id2entity[id] for id in ids]
    # print(f"similary_entities: {similary_entities}")
    entities = similary_entities

    print_text(f"question: {question}\n", color="red")
    print_text(f"entities: {entities}\n", color="red")

    all_rel_map = {}
    for entity in entities:
        rel_map = db.get_rel_map(entities=[entity], depth=depth, limit=limit)
        # print('graph query', entity, '\n', rel_map, '\n')
        all_rel_map.update(rel_map)
    
    # print_text(f"all_rel_map: {len(all_rel_map)}\n", color="blue")
    # print_text(f"all_rel_map: {all_rel_map}\n", color="blue")

    knowledge_sequences = []
    for k, v in all_rel_map.items():
        # print(k, type(v))
        kg_seqs = db.get_knowledge_sequence({k: v})
        knowledge_sequences.append(kg_seqs)

    # print_text(f"knowledge_sequences: {len(knowledge_sequences)}\n",
    #             color='red')
    # print_text(f"knowledge_sequences: {knowledge_sequences}\n",
    #             color='red')

    print([len(x) for x in knowledge_sequences])

    if pruning > 0:
        knowledge_sequences_pruning = []
        for kg_seqs in knowledge_sequences:
            # print(f"kg_seqs: {kg_seqs}")

            sorted_all_rel_scores = prunner.semantic_pruning_triplets(
                question, kg_seqs, rel_embeddings=None, topk=pruning
            )
            # print(f"sorted_all_rel_scores: {sorted_all_rel_scores}")

            kg_seqs = [rel for rel, _ in sorted_all_rel_scores]
            knowledge_sequences_pruning.append(kg_seqs)

        print([len(x) for x in knowledge_sequences_pruning])

        knowledge_sequences = knowledge_sequences_pruning

    return knowledge_sequences

def graphrag(
    query_type,
    dataset="rgb",
    db=None,
    ent_num=10,
    pruning=30,
    start=0,
    end=-1,
    device=0,
):

    log_file = f"./log_retireve/{dataset}_{query_type.replace(' ', '_')}_refine_ent{ent_num}_pruning{pruning}_falkor.json"
    save_log_file = log_file

    data = []

    if file_exist(log_file):
        data = read_json(file_path=log_file)
        print(f"load from {log_file}")

    proccessed_question = set([item["question"] for item in data])
    print(f"already process {len(proccessed_question)} question")

    if dataset == "rgb":
        rgb_info = get_rgb_info(file=query_type)
        questions, answers = rgb_info["questions"], rgb_info["answers"]
    elif dataset == "tqa":
        tqa_info = get_tqa_info()
        questions, answers = tqa_info["questions"], tqa_info["answers"]
    elif dataset == "multihop":
        multihop_info = get_multihop_info(q_type=query_type)
        questions, answers = multihop_info["questions"], multihop_info["answers"]
    elif dataset == "dragonball":
        dronball_info = get_dragonball_info(language="en", query_type=query_type)
        questions, answers = dronball_info["questions"], dronball_info["answers"]
    else:
        raise NotImplementedError(f"dataset {dataset}")

    if end == -1 or end > len(questions):
        end = len(questions)

    graph_db = Falkor(db)

    # if num > 0:
    #     questions, answers = questions[:num], answers[:num]
    questions = questions[start:end]
    answers = answers[start:end]


    entities_db: EntitiesDB = EntitiesDB(
        db_name=f"{dataset}_entities",
        entities=graph_db.entities,
        device=device,
        step=200,
        overwrite=False,
    )
    
    prunner = Pruning(
        model="BAAI/bge-large-en-v1.5",
        device=device,
        batch_size=10,
        embed_model=entities_db.embed_model,
        step=200,
    )

    for i, (question, answer) in enumerate(
        tqdm(zip(questions, answers), total=len(questions))
    ):
        if question in proccessed_question:
            continue
        proccessed_question.add(question)
        knowledge_sequences = retrieve(
            question,
            graph_db,
            entities_db,
            prunner=prunner,
            entnum=ent_num,
            limit=100000,
            pruning=pruning,
        )

        for kg_idx, kg_seqs in enumerate(knowledge_sequences):
            print(f"kg {kg_idx} has {len(kg_seqs)} seqs")

        knowledge_sequences_str = "".join(
            ["".join(kg_seqs) for kg_seqs in knowledge_sequences]
        )

        data.append(
            {
                "id": i,
                "context": knowledge_sequences,
                "context_str": knowledge_sequences_str,
                "question": question,
                "answer": answer,
            }
        )
        save_to_json(file_path=save_log_file, data=data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--num", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--ent", type=int, default=10, help="number of entities")
    parser.add_argument(
        "--limit",
        type=int,
        default=1000000,
        help="number of triples retrieved for each entity",
    )

    parser.add_argument("--pruning", type=int, default=-1)

    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--query_type", type=str, required=True)
    args = parser.parse_args()

    if args.end == -1:
        args.end = args.num

    if args.db is None:
        args.db = args.dataset

    print(args)

    device = f"cuda:{args.device}" if args.device >= 0 else "cpu"

    graphrag(
        dataset=args.dataset,
        db=args.db,
        ent_num=args.ent,
        pruning=args.pruning,
        start=args.start,
        end=args.end,
        device=device,
        query_type=args.query_type,
    )
