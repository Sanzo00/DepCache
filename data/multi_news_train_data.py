import json
import re
from collections import defaultdict


def group_by_first_entity(relations):
    first_entity_pattern = re.compile(r"^(.*?)(?:\s+<-|\s+-)")

    entity_relations = defaultdict(list)

    for relation in relations:
        match = first_entity_pattern.search(relation)
        if match:
            first_entity = match.group(1).strip()
            entity_relations[first_entity].append(relation)
        else:
            entity_relations["_unmatched"].append(relation)

    groups = list(entity_relations.values())

    filtered_groups = [group for group in groups if len(group) > 0]

    if not filtered_groups:
        return []

    return filtered_groups


def process_data(data, model="llama"):
    processed_data = []

    for item in data:
        new_item = {}

        if model == "llama":
            new_item["preamble"] = (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
            )
        elif model == "mistral":
            new_item["preamble"] = (
                "<s>[INST] You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
            )
        else:
            raise ValueError(f"Invalid model: {model}")

        generated_content = item.get("generated", "")
        try:
            json_match = re.search(r"```json\n(.*?)```", generated_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
                json_data = json.loads(json_str)

                two_hop_relations = json_data.get("two_hop_relations", [])

                if not two_hop_relations:
                    print("Skipping empty two_hop_relations")
                    continue

                # Create context_str
                context_str = "\n".join(two_hop_relations)
                new_item["context_str"] = context_str

                # Group relations by first entity
                grouped_relations = group_by_first_entity(two_hop_relations)

                if not grouped_relations or grouped_relations == [[]]:
                    print("Skipping data item with empty groups after grouping")
                    continue

                new_item["context"] = grouped_relations
            else:
                print("Skipping data item with no JSON match")
                continue
        except Exception as e:
            print(f"Error occurred during processing, skipping data item: {e}")
            continue

        new_item["question"] = "What does these 2-hop graphes convey?"

        if model == "llama":

            new_item["query"] = (
                "<|eot_id|>\\n<|start_header_id|>user<|end_header_id|>\\n\\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\\nQuestion: What does these 2-hop graphes convey?<|eot_id|>\\n<|start_header_id|>assistant<|end_header_id|>"
            )

            new_item["prompt"] = (
                new_item["preamble"]
                + new_item["context_str"]
                + "<|eot_id|>\\n<|start_header_id|>user<|end_header_id|>\\n\\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\\nQuestion: "
                + new_item["question"]
                + "<|eot_id|>\\n<|start_header_id|>assistant<|end_header_id|>"
            )
        elif model == "mistral":
            new_item["query"] = (
                "\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: What does these 2-hop graphes convey?\nAnswer: [/INST]"
            )

            new_item["prompt"] = (
                new_item["preamble"]
                + new_item["context_str"]
                + "\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: "
                + new_item["question"]
                + "\nAnswer: [/INST]"
            )
        else:
            raise ValueError(f"Invalid model: {model}")

        if "context" in item:
            new_item["document"] = item["context"]

        if "generated" in item:
            new_item["output"] = item["generated"]

        if "answer" in item:
            new_item["generated"] = item["answer"]

        for key, value in item.items():
            if key not in new_item and key not in ["context", "generated", "answer"]:
                new_item[key] = value

        if new_item.get("context") == [[]] or not new_item.get("context"):
            print("Final check found empty context, skipping")
            continue

        processed_data.append(new_item)

    return processed_data


def process_llama():

    data_path = "/home/yujy/rag-cache/depattn/cache/dragonball_llama3.json"
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_count = len(data)
        processed_data = process_data(data)
        processed_count = len(processed_data)

        output_path = "/home/yujy/rag-cache/data/llama_dragonball_data.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)

        print(
            f"Processing completed. Original data items: {original_count}, Processed data items: {processed_count}, Deleted data items: {original_count - processed_count}"
        )
        print(f"Output saved to {output_path}")

    except Exception as e:
        print(f"Error: {e}")


def process_mistral():

    data_path = "/home/yujy/rag-cache/data/graph_rag_data.json"

    try:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        original_count = len(data)
        processed_data = process_data(data)
        processed_count = len(processed_data)

        output_path = "/home/yujy/rag-cache/data/mistral_graph_rag_data.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, ensure_ascii=False, indent=2)

        print(
            f"Processing completed. Original data items: {original_count}, Processed data items: {processed_count}, Deleted data items: {original_count - processed_count}"
        )
        print(f"Output saved to {output_path}")

    except Exception as e:
        print(f"Error: {e}")
