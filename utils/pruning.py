import time
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.llm_env import EmbeddingEnv

from llama_index.core.utils import print_text

# embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5",
#                                    embed_batch_size=10)
embed_model = None


def calculate_tfidf_cosine_similarity(sentence1, sentence2):
    sentences = [sentence1, sentence2]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return similarity[0][0]


def calculate_embedding_cosine_similarity(sentence1, sentence2):
    global embed_model
    if not embed_model:
        embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5",
                                   embed_batch_size=10)
        print_text('pruning create embed_model\n', color='red')
    embed1 = np.array(embed_model.get_text_embedding(sentence1)).reshape(1, -1)
    embed2 = np.array(embed_model.get_text_embedding(sentence2)).reshape(1, -1)
    similarity = cosine_similarity(embed1, embed2)
    return similarity[0][0]


def get_text_embedding(text):
    global embed_model
    if not embed_model:
        embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5",
                                   embed_batch_size=10)
        print_text('create embed_model\n', color='red')
    # embedding = embed_model._get_text_embedding(text)
    embedding = embed_model.get_embedding(text)
    return embedding


def get_text_embeddings(texts, step=400):
    global embed_model
    if not embed_model:
        embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5",
                                   embed_batch_size=10)
        print_text('create embed_model\n', color='red')

    all_embeddings = []
    n_text = len(texts)
    # time_s = time.time()
    for start in range(0, n_text, step):
        input_texts = texts[start:min(start + step, n_text)]
        # print('process', len(input_texts))
        embeddings = embed_model.get_embeddings(input_texts)

        # print('start', start)
        all_embeddings += embeddings
    # time_e = time.time()
    # print(f'get_text_embeddings cost ({n_text}) {time_e - time_s:.3f}')
    # print(len(all_embeddings))
    return all_embeddings


def cosine_similarity_np(
    embeddings1,
    embeddings2,
) -> float:
    product = np.dot(embeddings1, embeddings2.T)

    norm1 = np.linalg.norm(embeddings1, axis=1, keepdims=True)
    norm2 = np.linalg.norm(embeddings2, axis=1, keepdims=True)

    norm_product = np.dot(norm1, norm2.T)
    cosine_similarities = product / norm_product

    return cosine_similarities


def simple_pruning(question, knowledge_sequence, clean_rel_map, topk=30):

    # rel_map = nebula_db.get_rel_map(q1_entity, limit=3000)
    # clean_rel_map = nebula_db.clean_rel_map(rel_map)

    all_rel_scores = []

    question_embed = np.array(get_text_embedding(question)).reshape(1, -1)

    # for ent, rels in clean_rel_map.items():
    rel_embeddings = get_text_embeddings(knowledge_sequence)
    if len(rel_embeddings) == 1:
        rel_embeddings = np.array(rel_embeddings).reshape(1, -1)
    else:
        rel_embeddings = np.array(rel_embeddings)
    # time_s = time.time()
    # similarity = cosine_similarity(question_embed, rel_embeddings)
    similarity = cosine_similarity_np(question_embed, rel_embeddings)[0]
    # time_e = time.time()
    # print(similarity.shape)
    # print(similarity[:10])
    # print(f'similarity time cost {time_e - time_s:.3f}')

    all_rel_scores += [
        (rel, score)
        for rel, score in zip(knowledge_sequence, similarity.tolist())
    ]
    # print(len(all_rel_scores))

    sorted_all_rel_scores = sorted(all_rel_scores,
                                   key=lambda x: x[1],
                                   reverse=True)

    # print('\n###########################')
    # for rel, score in sorted_all_rel_scores[:]:
    #     if 'Kristy sellar' in rel or 'Mayyas' in rel:
    #         print(rel, f'{score:.3f}')

    # print('\n###########################')
    # for rel, score in sorted_all_rel_scores[:topk]:
    #     print(rel, f'{score:.3f}')

    # print('\n###########################')
    # for rel, score in sorted_all_rel_scores[:topk]:
    #     print(rel)

    return sorted_all_rel_scores[:topk]


if __name__ == '__main__':
    texts = [f'{random.randint(1, 10000)}' for _ in range(50010)]

    # q_embedding = np.array(get_text_embedding(question))
    # embed1 = np.array(get_text_embedding('hello word'))

    # similarity1 = cosine_similarity(q_embedding.reshape(1, -1).reshape(1, -1), embed1.reshape(1, -1))
    # similarity2 = cosine_similarity(q_embedding.reshape(1, -1).reshape(1, -1), embed1.reshape(1, -1))

    # similarity3 = embed_model.similarity(q_embedding, embed1)
    # print(similarity1, similarity2, similarity3)

    # time_s = time.time()
    # for text in texts:
    #     embed_model.get_text_embedding(text)
    # time_e = time.time()
    # print(f'embed time cost {time_e - time_s:.3f}')

    # time_s = time.time()
    # embeddings = embed_model._get_text_embeddings(texts)
    # time_e = time.time()
    # print(len(embeddings[0]))
    # print(embeddings[0][:10])
    # print(f'embed time cost {time_e - time_s:.3f}')

    question = 'hhhh'
    embeddings = get_text_embeddings([question] + texts)

    q_embed = np.array(np.array(embeddings[0])).reshape(1, -1)
    embeds = np.array(np.array(embeddings[1:]))

    time_s = time.time()
    similarity = cosine_similarity(q_embed, embeds)
    time_e = time.time()
    print(similarity.shape)
    print(similarity[0][:10])
    print(f'similarity time cost {time_e - time_s:.3f}')

    time_s = time.time()
    similarity1 = cosine_similarity_np(q_embed, embeds)
    time_e = time.time()
    print(similarity.shape)
    print(f'similarity time cost {time_e - time_s:.3f}')
    print(similarity1[0][:10])

    # embed_model.similarity()
