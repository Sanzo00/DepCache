# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
from chatgpt import ChatGPT
from data.rgb_info import get_rgb_questions_answer
from data.multihop_info import get_multihop_questions_answer,get_multihop_infer_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer
from sklearn.model_selection import train_test_split
from utils import file_exist, read_json, save_to_json, create_dir
from tqdm import tqdm

def retrieve(question,
             db: NebulaDB,
             entities_db: EntitiesDB,
             limit=30,
             pruning=30,
             depth=2,
             entnum=10):

    # retrieve_extract_entities
    q_embeddings = entities_db.get_embedding(question)
    ids, distances = entities_db.search(q_embeddings, limit=entnum)
    # print(f'question: {question}')
    # print(f'ids: {ids}')
    # print(f'distances: {distances}')
    similary_entities = [entities_db.id2entity[id] for id in ids]
    # print(f"similary_entities: {similary_entities}")
    entities = similary_entities

    print_text(f"question: {question}\n", color='red')
    print_text(f"entities: {entities}\n", color='red')

    all_rel_map = {}
    for entity in entities:
        rel_map = db.get_rel_map(entities=[entity], depth=depth, limit=limit)
        # print('graph query', entity, '\n', rel_map, '\n')
        all_rel_map.update(rel_map)
    clean_rel_map = db.clean_rel_map(all_rel_map)

    knowledge_sequences = []

    for k, v in clean_rel_map.items():
        # print(k, type(v))
        kg_seqs = db.get_knowledge_sequence({k: v})
        knowledge_sequences.append(kg_seqs)

    # print_text(f"knowledge_sequences: {len(knowledge_sequences)}\n",
    #             color='red')

    from utils.pruning import semantic_pruning_triplets

    print([len(x) for x in knowledge_sequences])

    if pruning > 0:
        knowledge_sequences_pruning = []
        for kg_seqs in knowledge_sequences:
            sorted_all_rel_scores = semantic_pruning_triplets(question,
                                kg_seqs,
                                rel_embeddings=None,
                                topk=pruning)
            
            kg_seqs = [rel for rel, _ in sorted_all_rel_scores]
            knowledge_sequences_pruning.append(kg_seqs)

        print([len(x) for x in knowledge_sequences_pruning])

        knowledge_sequences = knowledge_sequences_pruning

    return knowledge_sequences

    # nodes = db.build_nodes(knowledge_sequence, rel_map)


##################################
# <|begin_of_text|><|start_header_id|>system<|end_header_id|>

# You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference documents that may help you in answering the user's question.
# - Title: Tengiz Zamtaradze
# Tengiz Zamtaradze( born Tbilisi, 2 January 1998) is a Georgian rugby union player.He plays as Hooker for Lelo Saracens in the Did 10.Played 2017 and 2018 U20 World Rugby Championships.He was called into the Georgia U20 squad for 2017 World Rugby Under 20 Championship.
# - Title: Jens Christian Berg
# Jens Christian Berg( 23 September 1775 – 4 June 1852) was a Norwegian lawyer and historian.
# <|eot_id|><|start_header_id|>user<|end_header_id|>

# Please write a high-quantify answer for the given question using only the provided search documents (some of which might be irrelevant).
# Question: Were both Jens Christian Hostrup and Tengiz Zamtaradze, born in the same place?<|eot_id|><|start_header_id|>assistant<|end_header_id|>
##################################

def graphrag(dataset='rgb', db=None, ent_num=10, limit=30, pruning=30, num=-1, shuffle=False):
    # from utils.llm_env import OllamaEnv
    # create_dir(f'./cache/{dataset}')
    if pruning > 0:
        log_file = f'./cache/{dataset}_ent{ent_num}_pruning{pruning}.json'
    else:
        log_file = f'./cache/{dataset}_ent{ent_num}_limit{limit}.json'

    if shuffle:
        log_file += '_shuffle'

    save_log_file = log_file

    data = []

    if file_exist(log_file):
        data = read_json(file_path=log_file)
        print(f"load from {log_file}")

    proccessed_question = set([item['question'] for item in data])
    print(f"already process {len(proccessed_question)} question")

    if dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif dataset == 'rgb2':
        questions, answers = get_rgb_questions_answer()
    elif dataset == 'tqa':
        from data.tqa_info import get_tqa_train_instances
        questions, answers, _ = get_tqa_train_instances(num_samples=10000)
    elif dataset == "multihop":
        questions,answers = get_multihop_infer_questions_answer()
    else:
        raise NotImplementedError(f"dataset {dataset}")
    
    if shuffle:
        random_indices = list(range(len(questions)))
        import random
        random.shuffle(random_indices)
        questions = [questions[i] for i in random_indices]
        answers = [answers[i] for i in random_indices]

    # 手动指定处理的文档范围，用于并行生成（TODO：后续可以改成一个参数）
    # questions = questions[5200:5400]
    # answers = answers[5200:5400]
    # save_log_file += '_5200-5400'

    graph_db = NebulaDB(db)
    if num > 0:
        questions, answers = questions[:num], answers[:num]
    entities_db: EntitiesDB = EntitiesDB(db_name=f'{dataset}_entities',
                                         entities=graph_db.entities,
                                         device="cuda:1",
                                         overwrite=False)

    for i, (question, answer) in enumerate(
            tqdm(zip(questions, answers), total=len(questions))):
        if question in proccessed_question:
            continue
        proccessed_question.add(question)
        knowledge_sequences = retrieve(question,
                                       graph_db,
                                       entities_db,
                                       entnum=ent_num,
                                       limit=limit,
                                       pruning=pruning)
        knowledge_sequences = [[seq + '\n' for seq in kg_seqs]
                               for kg_seqs in knowledge_sequences]

        for kg_idx, kg_seqs in enumerate(knowledge_sequences):
            print(f'kg {kg_idx} has {len(kg_seqs)} seqs')

        knowledge_sequences_str = ''.join(
            [''.join(kg_seqs) for kg_seqs in knowledge_sequences])

        data.append({
            "id": i,
            "context": knowledge_sequences,
            "context_str": knowledge_sequences_str,
            "question": question,
            "answer": answer,

        })
        save_to_json(file_path=save_log_file, data=data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--num", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=1000000,
                        help='number of triples retrieved for each entity')
    
    parser.add_argument("--pruning",
                        type=int,
                        default=-1)
    args = parser.parse_args()

    ##### usage
    ### 不加pruning
    # python graphrag.py --dataset rgb --limit 30 --num 5

    ### 加pruning
    # python graphrag.py --dataset rgb --pruning 30 --num 5


    if args.db is None:
        args.db = args.dataset

    print(args)
    graphrag(dataset=args.dataset, db=args.db, ent_num=args.ent, limit=args.limit, pruning=args.pruning, num=args.num, shuffle=args.shuffle)