# import datetime
# from utils.rag import RAG, GraphRAG, VectorRAG, HybridRAG
import json
import matplotlib.pyplot as plt
import numpy as np
from utils.base import get_date_now
from collections import Counter
from data.multihop_info import (
    # get_multihop_questions_answer,
    get_multihop_infer_questions_answer)
from llama_index.core.utils import print_text
from data.rgb_info import (
    get_rgb_questions_answer,
    # get_rgb_info,
    # checkanswer
)
# import time
from tqdm import tqdm
from database.milvus import myMilvus
# import torch
from data.squad_info import get_squad_info
from data.musique_info import get_musique_info

from utils.base import (file_exist, save_to_json, read_json)
from utils.llm_env import (
    OllamaEnv,
    EmbeddingEnv,
    # VllmEnv
)
from utils.rag_env import (
    GraphLLMEnv,
    # VectorLLMEnv
)
from database.milvus import MilvusDB
from utils.timer import Timer
import argparse
# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType
from utils.prompt import (
    llama3_keyword_prompt_template,
    # llama3_keyword_synonyms_prompt_template
)


def plot_cdf(access_counts, dataset, output_file_name='cdf_access_counts.png'):
    ########################
    # import numpy as np
    # data = [1, 2, 2, 3, 4, 4, 4, 5, 6, 6, 7]
    # counts = np.bincount(data)
    # probabilities = counts / len(data)
    # probabilities = sorted(probabilities, reverse=True)
    # cdf = np.cumsum(probabilities)
    # print('cdf', cdf)
    ########################

    # Sort access counts in descending order
    access_counts = np.array(sorted(access_counts, reverse=True))
    cdf = np.cumsum(access_counts) / np.sum(access_counts) * 100

    # print(cdf[:10])
    # print(np.cumsum(access_counts)[:10])
    # print(np.sum(access_counts))

    # Generate x-axis ratio (0 to 100)
    n = len(cdf)
    x = np.arange(0, n) / n * 100

    plt.figure(figsize=(3, 1.5))
    ax1 = plt.subplot(111)

    ax1.set_yticks(np.linspace(0, 100, 5))
    ax1.set_xticks(np.linspace(0, 100, 5))
    ax1.set_ylim((0, 100))
    ax1.set_xlim((0, 100))

    # Plot uniform
    plt.plot(np.linspace(0, 100, 10),
             np.linspace(0, 100, 10),
             label='Uniform Distribution',
             color='orange')

    # Plot CDF curve
    # plt.step(x, cdf, where='post', label='Graph Retrieve', color='blue')
    plt.plot(x, cdf, label='Graph Retrieve', color='blue', zorder=1)

    target = 20
    index = np.abs(x - target).argmin()
    # plt.scatter(x[index], cdf[index], c='r', s=20)

    text_x_pos = min(100, x[index] + 20)
    text_y_pos = min(100, cdf[index] + 10)
    print(text_x_pos, text_y_pos)
    plt.text(text_x_pos,
             text_y_pos,
             f'({x[index]:.0f}%,{cdf[index]:.0f}%)',
             fontsize=11,
             color='red',
             ha='right')

    print(x[index], cdf[index])
    plt.scatter(x[index], cdf[index], c='r', s=15, zorder=2)

    ax1.set_xlabel('Ratio of entities (%)', fontsize=11)  # , labelpad=1
    ax1.set_ylabel('CDF (%)', fontsize=11)  # , labelpad=1

    # plt.title(f'{dataset} dataset', fontsize=11)
    plt.grid(True)

    plt.legend(loc='best', fontsize=8)

    # Save the plot
    plt.savefig(output_file_name, dpi=300, bbox_inches='tight')
    print(f"Saved to {output_file_name}")


def get_text_embeddings(texts, embed_model, step=400):
    all_embeddings = []
    n_text = len(texts)
    for start in range(0, n_text, step):
        input_texts = texts[start:min(start + step, n_text)]
        embeddings = embed_model.get_embeddings(input_texts)
        all_embeddings += embeddings
    return all_embeddings


def get_entities(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        triplets = json.load(file)
    l_entities = [str(x) for x, _, _ in triplets]
    r_entities = [str(x) for _, _, x in triplets]
    entities = set(l_entities + r_entities)
    print(f"entities {len(entities)}, triplets {len(triplets)}")
    return entities


# def search_for_paragraphs(index, search_term, num_results):
#     search_vector = embed_model.get_embeddings(search_term)
#     search_vector = np.array(search_vector).astype('float32')
#     distances, indexes = index.search(search_vector, num_results)
#     return distances, indexes


class EntitiesDB:

    def __init__(self,
                 db_name='entities',
                 embed_name="BAAI/bge-large-en-v1.5",
                 entities=None,
                 overwrite=True,
                 verbose=False):
        self.embed_model = EmbeddingEnv(embed_name=embed_name)
        self.entities = entities
        self.db_name = db_name

        self.id2entity = {i: entity for i, entity in enumerate(self.entities)}

        self.milvus_client = myMilvus()
        self.timer = Timer(verbose=verbose)

        create_new_db = True

        if self.milvus_client.has_collection(db_name):
            print(f"exist {self.milvus_client.has_collection(db_name)}")
            print(f"count {self.milvus_client.get_vector_count(db_name)}")
            print(f"entities {len(entities)}")

        if entities and self.milvus_client.has_collection(
                db_name) and self.milvus_client.get_vector_count(
                    db_name) == len(entities):
            create_new_db = False
            print(f"{db_name} is existing!")

        overwrite = overwrite or create_new_db

        if overwrite:
            assert entities, 'need specify the entities when create new vector database.'

        self.db = MilvusDB(db_name,
                           1024,
                           overwrite=overwrite,
                           metric='COSINE',
                           verbose=False)
        if overwrite:
            # Strong, Bounded, Eventually, Session
            self.db.create(consistency_level="Strong")
            self.generate_embedding_and_insert()

        self.db.load()

    def generate_embedding_and_insert(self):
        print(
            f'start generate emebedding for {self.db_name} and insert to database...'
        )
        step = 150
        # time.sleep(0.5)
        n_entities = len(self.entities)
        for i in tqdm(range(0, n_entities, step),
                      f'insert vector to {self.db_name}'):
            start_idx = i
            end_idx = min(n_entities, i + step)
            # print(start_idx, end_idx)
            # print(start_idx, end_idx)
            embeddings = self.get_embedding(self.entities[start_idx:end_idx])
            ids = list(range(start_idx, end_idx))
            self.insert(ids, embeddings)
            assert len(ids) == len(embeddings)
            # print(ids)
            # if i % (step *  10) == 0:
            #     print(f'{get_date_now()} insert {len(ids)} vectors')

    def get_embedding(self, query):
        with self.timer.timing('embedding_one_query'):
            if isinstance(query, list):
                ret = self.embed_model.get_embeddings(query)
            else:
                ret = self.embed_model.get_embedding(query)
        return ret

    def search(self, query_embedding, limit=3):
        assert isinstance(query_embedding, list)
        if not isinstance(query_embedding[0], list):
            query_embedding = [query_embedding]

        with self.timer.timing('search'):
            ids, distances = self.db.search(query_embedding, limit=limit)
        return (ids, distances)

    def insert(self, id, query_embedding):
        if not isinstance(id, list):
            id = [id]
            query_embedding = [query_embedding]

        with self.timer.timing('search'):
            self.db.insert([id, query_embedding])


def llm_extract_entities(questions, graph_env: GraphLLMEnv):
    entity_llm = graph_env.entity_llm
    data = []
    for question in tqdm(questions, desc='Processing Questions'):
        # for question in questions[:]:
        if 'llama3' in entity_llm.llm_model_name:
            q_entities = graph_env.get_entities_without_synonmy_json(
                query_str=question,
                keyword_prompt_template=llama3_keyword_prompt_template)
        else:
            q_entities = graph_env.get_entities_without_synonmy(question)

        if len(q_entities) == 0:
            continue

        data.append({
            'question': question,
            'entities': q_entities,
        })
        print_text(f"question: {question}\n", color='red')
        print_text(f"entities: {q_entities}\n", color='red')
    return data


def embedding_match_entities(questions, dataset, limit=5):
    all_entities = get_entities(
        f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')
    all_entities = sorted(list(all_entities))
    entities_db: EntitiesDB = EntitiesDB(db_name=f'{dataset}_entities',
                                         entities=all_entities,
                                         overwrite=False)
    data = []
    for question in tqdm(questions, desc='Processing Questions'):
        q_embeddings = entities_db.get_embedding(question)
        ids, distances = entities_db.search(q_embeddings, limit=limit)
        similary_entities = [entities_db.id2entity[id] for id in ids]
        # print(f"similary_entities: {similary_entities}")
        q_entities = similary_entities
        # self.logger.add('entities', entities)
        data.append({
            'question': question,
            'entities': q_entities,
        })
        print_text(f"question: {question}\n", color='red')
        print_text(f"entities: {q_entities}\n", color='red')
    return data


def get_question_entities(dataset,
                          questions,
                          method='embedding',
                          entity_llm_model=None,
                          generate_llm_model=None,
                          limit=5):
    from utils.base import create_dir
    create_dir('./log')
    if method == 'llm':
        json_file = f'./log/{dataset}_{entity_llm_model}_question_entities.json'
    else:
        json_file = f'./log/{dataset}_embedding_{limit}_question_entities.json'

    if file_exist(json_file):
        print(f"read json from {json_file}")
        data = read_json(json_file)
        return data

    if method == "llm":
        entity_llm = OllamaEnv(llm_model_name=entity_llm_model)
        generate_llm = OllamaEnv(llm_model_name=generate_llm_model)
        graph_env = GraphLLMEnv(generate_llm=generate_llm,
                                entity_llm=entity_llm)
        data = llm_extract_entities(questions=questions, graph_env=graph_env)
    elif method == 'embedding':
        data = embedding_match_entities(questions=questions,
                                        dataset=dataset,
                                        limit=limit)
    save_to_json(file_path=f'{json_file}_{get_date_now()}', data=data)
    save_to_json(file_path=f'{json_file}', data=data)

    return data


def get_entity_frequency_with_similary_entities(db_entities, question_entities,
                                                entity_db: EntitiesDB):
    assert isinstance(db_entities, set)
    counter = Counter()
    for item in question_entities[:]:
        q_entities = item['entities']
        q_embeddings = entity_db.get_embedding(q_entities)
        ids, distances = entity_db.search(q_embeddings)
        similary_entities = [entity_db.id2entity[id] for id in ids]
        entities = set(q_entities) | set(similary_entities)
        ### test one entity
        # for entity in q_entities:
        #     q_embeddings = entity_db.get_embedding(entity)
        #     ids, distances = entity_db.search(q_embeddings)
        #     similary_entities = [entity_db.id2entity[id] for id in ids]
        #     print(entity)
        #     print(similary_entities)
        #     print()
        hit_entities = entities & db_entities
        # print(hit_entities)
        counter.update(hit_entities)
    frequency = [count for _, count in counter.items()]
    return frequency


def get_entity_frequency_only_question(question_entities):
    counter = Counter()
    for item in question_entities:
        q_entities = item['entities']
        counter.update(q_entities)
    frequency = [count for _, count in counter.items()]
    return frequency


def get_entity_frequency(db_entities, question_entities):
    assert isinstance(db_entities, set)
    counter = Counter()
    for item in question_entities:
        q_entities = item['entities']
        hit_entities = set(q_entities) & db_entities
        counter.update(hit_entities)
    frequency = [count for _, count in counter.items()]
    return frequency


def plot_entity_frequency(dataset,
                          question_entities,
                          db_entities,
                          method='embedding'):
    entity_frequency = get_entity_frequency(db_entities, question_entities)
    # entity_frequency = get_entity_frequency_only_question(question_entities)
    plot_cdf(entity_frequency,
             dataset=dataset,
             output_file_name=f'./pdf/{dataset}_{method}_hot_retrieve.pdf')
    plot_cdf(entity_frequency,
             dataset=dataset,
             output_file_name=
             f'./pdf/{dataset}_{method}_hot_retrieve_{get_date_now()}.pdf')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="")

    parser.add_argument("--generate",
                        type=str,
                        help="generate model",
                        default='llama2:13b')
    parser.add_argument("--entity",
                        type=str,
                        help="extract entity model (for GraphRAG)",
                        default='gemma:2b-instruct')

    parser.add_argument("--dataset", type=str, help="dataset", default='rgb')
    parser.add_argument("--num", type=int, help="number question", default=20)

    args = parser.parse_args()
    print(args)

    if args.dataset == 'rgb':
        questions, _ = get_rgb_questions_answer()
    elif args.dataset == 'multihop':
        # questions, _ = get_multihop_questions_answer()
        questions, _ = get_multihop_infer_questions_answer()
    elif args.dataset == 'squad':
        # _, questions, _ = get_squad_info(name='train')
        # print(f"context {len(questions)}")
        # import random
        # sample_questions = random.sample(questions, int(len(questions) * 0.01))
        # # sample_questions = random.sample(questions, int(len(questions) * 0.005))
        # questions = [q for qs in sample_questions for q in qs]
        # print(f"flat question {len(questions)}")

        # _, questions, _ = get_squad_info(name='train', num=20)
        _, questions, _ = get_squad_info(name='train')
        questions = [q for qs in questions for q in qs]
        print(f"flat question {len(questions)}")
        # exit(0)
    elif args.dataset == 'musique':
        _, questions, _ = get_musique_info()
    else:
        raise NotImplementedError

    all_entities = get_entities(
        f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')

    # entity_llm_model = 'llama3.2:3b'
    # entity_llm_model = 'gemma:2b-instruct'
    # generate_llm_model = 'llama2:7b'

    llm_extract_question_entities = get_question_entities(
        dataset=args.dataset,
        questions=questions,
        entity_llm_model=args.entity,
        generate_llm_model=args.generate,
        method='llm')

    plot_entity_frequency(dataset=args.dataset,
                          question_entities=llm_extract_question_entities,
                          db_entities=all_entities,
                          method='llm')

    limit = 30
    embeding_match_question_entities = get_question_entities(
        dataset=args.dataset,
        questions=questions,
        entity_llm_model=args.entity,
        generate_llm_model=args.generate,
        method='embedding',
        limit=limit)

    plot_entity_frequency(dataset=args.dataset,
                          question_entities=embeding_match_question_entities,
                          db_entities=all_entities,
                          method=f'embedding_{limit}')

    # sorted_entities = sorted(list(all_entities))
    # n_entities = len(sorted_entities)
    # print(f"entities num {n_entities}")
    # print(sorted_entities[:10])
