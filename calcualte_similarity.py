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
from utils.openai_env import OpenAIEnv

from llama_index.embeddings.huggingface import HuggingFaceEmbedding


embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
from collections import OrderedDict
import random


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

def get_querylist(file_path):
    instances = []
    with open(file_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    seen_queries = set()  # 用于跟踪已经添加的查询，避免重复
    query_list = []  # 用于保持查询的顺序

    for instance in instances:
        query = instance['query']
        if query not in seen_queries:  # 检查查询是否已经在列表中
            seen_queries.add(query)  # 标记此查询已处理
            query_list.append(query)  

    print(f"Unique queries ({len(query_list)}):")
    return query_list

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


def generate_base_query(query):
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    openai_env = OpenAIEnv()
    llm = openai_env.llm
    # for i in range(length):
    #     print(query_list[i])
    template = (
    "I will provide you with a question, and I would like you to generate one similar question based on the topic or theme of the original question. The similar question should be varied in wording but maintain the core focus of the original question. \n"
    "here is an example\n"
    "Original Question: What are the health benefits of eating apples?\n"
    "Similar Questions:\n"
    "How does consuming apples affect your health?"
    "\n---------------------\n"
    "This is my original question:{origin}\n"
    )

    # origin = "When is the premiere of 'Carole King & James Taylor: Just Call Out My Name'?"
    origin = query
    prompt = template.format(origin=origin)
    answer = llm.complete(prompt).text
    print("llm answer:"+answer)
    # similar_query = extract_question(answer)
    # print("extract_question:"+similar_query)
    return answer

def extract_question(answer_text):
    try:
        # 定位“Similar Question:”文本并提取之后的部分作为相似问题
        prefix = "Similar Question: "
        start_index = answer_text.find(prefix)
        if start_index != -1:
            # 找到了前缀，提取相似问题
            start_index += len(prefix)
            similar_question = answer_text[start_index:].strip()
            return similar_question
        else:
            # 如果没有找到前缀，返回一个错误消息或空字符串
            return "Could not extract the question."
    except Exception as e:
        # 通用错误处理，返回错误消息
        return f"Error extracting question: {e}"

def load_json_objects(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON from line: {e}")
    return data

# 使用修改后的加载函数



def generate_to_dataset(query_list,ratio,file_path,new_file_path):
    if(ratio>=1):
        print("ratio must be range(0,1)")
        return 
    with open(file_path, 'r') as f:
        data = load_json_objects(file_path)
    
    length = len(query_list)
    num = int((ratio*length)/(1-ratio))
    new_data = []
    for i in range(10):
        random_number = random.randint(0, length - 1)  
        print("rand id:",random_number)
        original_instance = data[random_number]  
        new_query = generate_base_query(query_list[random_number])
        similar_query = extract_question(new_query)

        # 创建一个新的元素，除了query部分不同，其他与原始实例相同
        new_instance = {
            "id": original_instance["id"],  
            "query": similar_query,
            "answer": original_instance["answer"],
            "positive": original_instance["positive"],
            "negative": original_instance["negative"]
        }
        new_data.append(new_instance)

    
    updated_data = data + new_data

    # 写入到一个新的JSON文件
    with open(new_file_path, 'w') as f:
        json.dump(updated_data, f, indent=4)





if __name__ == '__main__':
    # query1 = "When is the premiere of 'Carole King & James Taylor: Just Call Out My Name'?"
    # query2 = "What is the release date for the 'Carole King & James Taylor: Just Call Out My Name' premiere?"
    # similarity_score = calculate_similarity(query1, query2)
    # print(f"The cosine similarity between the queries is: {similarity_score}")
    file_path = './data/stroage_query/en.json'
    new_file_path = './data/stroage_query/new_en.json'
    query_list = get_querylist(file_path)
    # for i in range(10):
    #     print(query_list[i])
    # similarity_matrix = calculate_similarity_matrix(query_set)
    # print(f"Similarity matrix shape: {similarity_matrix.shape}")
    # save_similarity_matrix_txt(similarity_matrix, 'similarity_matrix.txt')
    # print("Similarity matrix saved as similarity_matrix.txt.")
    # generate_base_query(query_list)
    generate_to_dataset(query_list,0.25,file_path,new_file_path)






