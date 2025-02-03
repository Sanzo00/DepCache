import json


def read_crag_dataset(file_path, limit: int = None):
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
            query = data["query"]  # 问题
            answer = data["answer"]  # 标准答案
            domain = data["domain"]  # 领域
            question_type = data["question_type"]  # 问题类型
            snippet = []
            if "search_results" in data:
                search_results = data["search_results"]
                snippet = [result["page_snippet"] for result in search_results]
                # print(len(snippet))
            else:
                print("not in")
                assert False

            instances.append(
                {
                    "question": query,
                    "expected_answer": answer,
                    "question_type": question_type,
                    "domain": domain,
                    "snippet": snippet,
                }
            )
            if limit and len(instances) >= limit:
                break
    return instances


def print_instance(instance):
    for k, v in instance.items():
        print(f"{k}: {v}")
    print()


if __name__ == "__main__":
    import os

    home_dir = os.path.expanduser("~")
    file_path = os.path.join(
        home_dir, "rag-cache/data/CRAG/crag_task_1_v2/crag_task_1_v2.jsonl"
    )
    # file_path = './CRAG/crag_task_3_v2/crag_task_3_v2_0.jsonl'

    instances = read_crag_dataset(file_path, limit=30000)
    print(len(instances))
    print(instances[0].keys())

    # snippets = read_crag_context(file_path, limit=30)
    # print(snippets)
    # print(len(snippets))
