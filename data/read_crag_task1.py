import json
import os
# task1_v3
'''
interaction_id id、query_time 查询时间、domain 领域、question_type 问题类型、
static_or_dynamic 静态或动态、query 查询、answer 答案、search_results 包含五个网页信息，可能包含与问题相关的信息
一个网页信息search_results由如下内容组成:
page_name 网页标题、page_url 网页地址、page_snippet 网页清洗后的文本内容、
page_result 直接返回的未经清洗的网页、page_last_modified 页面最后一次修改时间
'''
# 仅读取相关上下文
def read_crag_context(file_path):
    snippets = []
    with open(file_path, 'r') as f:
        line_cnt = 0
        for line in f:
            data = json.loads(line)
            if 'search_results' in data:
                search_results = data['search_results']
                for result in search_results:
                    snippet = result.get('page_snippet', '')
                    if snippet:  # 检查snippet是否为空
                        snippets.append(snippet)
            # line_cnt += 1
            # if line_cnt >= 700:
            #     break
    return snippets

# 读取问题与标准答案等
def read_crag_dataset(jsonl_file_path):
    instances = []
    line_cnt = 0
    
    with open(jsonl_file_path, 'r') as file:
        for line in file:
            data = json.loads(line)
            query = data["query"]  # 问题
            answer = data["answer"]  # 标准答案
            domain = data["domain"]  # 领域
            question_type = data["question_type"]  # 问题类型
            

            instances.append({
                "question": query,
                "expected_answer": answer,
                "question_type": question_type,
                "domain": domain,
            })
            # line_cnt += 1
            # if line_cnt >= 20:
            #     break
    
    return instances


# file_path = "/home/hdd/zhangyz/data/crag_task1_v3/crag_task_1_dev_v3_release.jsonl"
# instances = read_crag_context(file_path)
# dataset = read_crag_dataset(file_path)
# print(instances[0])
# print(dataset[0])