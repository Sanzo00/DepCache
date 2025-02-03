import json
import os

from llama_index.core import Document

from data.paths import CRAG_TASK1_DATAPATH, CRAG_TASK3_DATAPATH


def read_crag_dataset(file_path):
    """
    interaction_id id、query_time 查询时间、domain 领域、question_type 问题类型、
    static_or_dynamic 静态或动态、query 查询、answer 答案、search_results 包含五个网页信息，可能包含与问题相关的信息
    一个网页信息search_results由如下内容组成:
    page_name 网页标题、page_url 网页地址、page_snippet 网页清洗后的文本内容、
    page_result 直接返回的未经清洗的网页、page_last_modified 页面最后一次修改时间
    """
    instances = []
    with open(file_path, "r") as file:
        for line in file:
            data = json.loads(line)
            query = data["query"]
            answer = data["answer"]
            domain = data["domain"]
            question_type = data["question_type"]
            snippets = []

            if "search_results" in data:
                search_results = data["search_results"]
                for result in search_results:
                    snippet = result.get("page_snippet", "")
                    if snippet:
                        snippets.append(snippet)

            instances.append(
                {
                    "question": query,
                    "expected_answer": answer,
                    "question_type": question_type,
                    "domain": domain,
                    "snippets": snippets,
                }
            )

    return instances


def print_instance(instance):
    for k, v in instance.items():
        if k == "search_results":
            print(f"key:({k}), value: ({type(v)})", len(v), type(v[0]), v[0].keys())
        else:
            print(f"key:({k}), value: ({v})")


def get_crag_docs(data_file):
    snippets = []
    with open(data_file, "r") as f:
        for line in f:
            data = json.loads(line)
            if "search_results" in data:
                search_results = data["search_results"]
                for result in search_results:
                    snippet = result.get("page_snippet", "")
                    if snippet:  # 检查snippet是否为空
                        snippets.append(snippet)

    alpha_count = sum([len(x) for x in snippets])
    word_count = sum([len(x.split(" ")) for x in snippets])
    print(f"text_list: {len(snippets)}, alpha: {alpha_count}, word_count: {word_count}")
    crag_docs = [Document(text=t) for t in snippets]
    return crag_docs


def crag_task1_data():
    task1_file_path = os.path.join(CRAG_TASK1_DATAPATH, "crag_task_1_v2.jsonl")
    return read_crag_dataset(task1_file_path)


def crag_task3_data():

    task3_file_paths = []
    for i in range(10):
        task3_file_paths.append(
            os.path.join(CRAG_TASK3_DATAPATH, f"crag_task_3_v2_{i}.jsonl")
        )

    instances = [read_crag_dataset(file_path) for file_path in task3_file_paths]
    return instances
