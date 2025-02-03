import json

vector_file_path = "VectorRAG7b.json"
graph_file_path = "GraphRAG7b.json"
hybrid_file_path = "HybridRAG7b.json"

###统计Vector，Graph错，但是Hybrid对的 并分析问题类型


def load_json(file_path):
    with open(file_path, "r") as file:
        return json.load(file)


def analyze_responses(vector_data, graph_data, hybrid_data):
    incorrect_vector_graph_correct_hybrid = []

    for i, (vector_item, graph_item, hybrid_item) in enumerate(
        zip(vector_data, graph_data, hybrid_data)
    ):
        if (
            not vector_item["label"]
            and not graph_item["label"]
            and hybrid_item["label"]
        ):
            incorrect_vector_graph_correct_hybrid.append(
                {
                    "id": vector_item["id"],
                    "question": vector_item["question"],
                    "answer": vector_item["answer"],
                    "vector_response": vector_item["response"],
                    "graph_response": graph_item["response"],
                    "hybrid_response": hybrid_item["response"],
                    "nodes_text": hybrid_item["nodes_text"],
                    "type": "Mismatch in vector and graph, correct in hybrid",
                }
            )

    return incorrect_vector_graph_correct_hybrid


if __name__ == "__main__":

    vector_data = load_json(vector_file_path)
    graph_data = load_json(graph_file_path)
    hybrid_data = load_json(hybrid_file_path)

    analysis_result = analyze_responses(vector_data, graph_data, hybrid_data)

    for item in analysis_result:
        print(json.dumps(item, indent=4, ensure_ascii=False))

    with open("analysis_result7b.json", "w") as file:
        json.dump(analysis_result, file, indent=4, ensure_ascii=False)
