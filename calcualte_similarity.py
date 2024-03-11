import logging
import sys
import os
import time
import json
import argparse
import numpy as np

from llama_index.core import (
    download_loader,
    load_index_from_storage,
    VectorStoreIndex,
    KnowledgeGraphIndex,
    StorageContext,
    ServiceContext,
    SimpleKeywordTableIndex,
)

from database.milvus import MilvusDB

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
from collections import OrderedDict


def get_embedding(query_str):
    embedding = embed_model.get_text_embedding(query_str)
    # embedding = [1,2,3,4]
    return embedding

def calculate_similarity(query1, query2):
    # 获取两个查询的嵌入向量
    embedding1 = get_embedding(query1)
    embedding2 = get_embedding(query2)
    
    # 计算向量的点积
    dot_product = np.dot(embedding1, embedding2)
    
    # 计算向量的欧几里得范数（长度）
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    # 计算余弦相似度
    similarity = dot_product / (norm1 * norm2)
    
    similarity_rounded = round(similarity, 6)
    
    return similarity_rounded

def get_queryset(file_path):


    instances = []
    with open(file_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    query_set = set()

    for instance in instances:
        # 从每个实例中提取query并添加到集合中
        query = instance['query']
        query_set.add(query)

    print(f"Unique queries ({len(query_set)}):")

    return query_set

def calculate_similarity_matrix(query_set):
    # 将query_set转换为列表以保持顺序
    query_list = list(query_set)
    
   
    # N = len(query_list)
    N = 30
    similarity_matrix = np.zeros((N, N))
    
    # 计算每对查询的相似度
    for i in range(N):
        for j in range(N):
            if i <= j:  # 避免重复计算
                similarity = calculate_similarity(query_list[i], query_list[j])
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity  
                
    return similarity_matrix

def save_similarity_matrix_txt(matrix, file_path):
    np.savetxt(file_path, matrix, fmt='%0.6f') 



if __name__ == '__main__':
    query1 = "When is the premiere of 'Carole King & James Taylor: Just Call Out My Name'?"
    query2 = "The genre of the drama \"Good Sam\" is what?"
    similarity_score = calculate_similarity(query1, query2)
    print(f"The cosine similarity between the queries is: {similarity_score}")
    file_path = './data/stroage_query/en.json'
    query_set = get_queryset(file_path)
    similarity_matrix = calculate_similarity_matrix(query_set)
    print(f"Similarity matrix shape: {similarity_matrix.shape}")
    save_similarity_matrix_txt(similarity_matrix, 'similarity_matrix.txt')
    print("Similarity matrix saved as similarity_matrix.txt.")






