from llama_index.core.utils import print_text
from tqdm import tqdm
from database.milvus import myMilvus
from utils.llm_env import (
    OllamaEnv,
    EmbeddingEnv,
)
import time
from utils.rag_env import (
    GraphLLMEnv,
    # VectorLLMEnv
)
from database.milvus import MilvusDB
from utils.timer import Timer
from database.nebulagraph import NebulaDB
from utils.pruning import (semantic_pruning_triplets)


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


def postprocess(question, graph_db: NebulaDB, knowledge_sequence):
    triplet2id = graph_db.triplet2id
    triplet_embeddings = graph_db.triplet_embeddings

    if len(knowledge_sequence) == 0:
        return []
    time_postprocess = -time.time()
    kg_triplets = graph_db.kg_seqs_to_triplets(knowledge_sequence)
    kg_triplets = [' '.join(triplet) for triplet in kg_triplets]

    # get embedding by index
    time_triplet_embedding = -time.time()
    embedding_idxs = [
        triplet2id[triplet] for triplet in kg_triplets if triplet in triplet2id
    ]
    embeddings = triplet_embeddings[embedding_idxs]
    time_triplet_embedding += time.time()

    # semantic pruning
    time_pruning = -time.time()
    sorted_all_rel_scores = semantic_pruning_triplets(
        question, kg_triplets, rel_embeddings=embeddings, topk=30)
    time_pruning += time.time()

    time_postprocess += time.time()

    print_text(f'kg postprocess: {time_postprocess:.4f}\n', color='red')
    print(f"triplet_embedding cost {time_triplet_embedding:.4f}")
    print(f"time_pruning cost {time_pruning:.4f}")

    return sorted_all_rel_scores


def main():
    # environments setup
    entity_llm = OllamaEnv(llm_model_name='gemma:7b-instruct')
    generate_llm = OllamaEnv(llm_model_name='llama2:7b')

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)
    graph_db = NebulaDB('rgb')

    question = "What is the name of Elon Musk's new AI company?"

    # extract entities from question
    entities = graph_env.extract_keyword(question=question)

    # retrieve triplets from graph database
    rel_map = graph_db.get_rel_map(entities=entities, depth=2, limit=10000)
    clean_rel_map = graph_db.clean_rel_map(rel_map)
    knowledge_sequence = graph_db.get_knowledge_sequence(clean_rel_map)

    for i in range(3):
        postprocess(question, graph_db, knowledge_sequence)


if __name__ == '__main__':
    main()