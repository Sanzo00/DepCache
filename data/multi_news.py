import argparse
import concurrent.futures
import json
import os
import time
from typing import Any, Dict, List, Tuple

import tqdm
from datasets import load_dataset
from openai import OpenAI

dataset = load_dataset("allenai/multinews_dense_mean")


def get_multi_news_data():
    train_documents = dataset["train"]["document"]
    train_summarys = dataset["train"]["summary"]

    return train_documents, train_summarys


template = """
#### Process
**Identify Named Entities**: Extract entities based on the given entity types, ensuring they appear in the order they are mentioned in the text.
**Establish Triplets (One-hop Relations)**: Form triples with reference to the provided predicates, in the order they appear in the text.
**Build Two-hop Relations**: Connect entities that share a common intermediary entity, creating paths that span two relationships.

Your final response should follow this format:

**Output:**
```json
{{
    "entities": # type: Dict
    {{
        "Entity Type": ["entity_name"]
    }},
    "two_hop_relations":
    [
        "start_entity <-first_relation-> middle_entity -second_relation-> end_entity\n",
        ...
    ]
}}
```

### Task:
Your task is to perform named entity recognition (NER) and knowledge graph triple extraction based on the following documents and summary. You need to extract the 2-hop graph as completely as possible, the more the better. Try to cover all your recognized entities.

**Input:**

- document
{document}

- summary
{summary}
"""


def call_api(api_key, document, summary):
    prompt = template.format(document=document, summary=summary)

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": prompt},
        ],
        max_tokens=8192,
        temperature=1.0,
        stream=False,
    )
    return response.choices[0].message.content


def process_sample(args: Tuple[str, int, str, str]) -> Dict[str, Any]:
    api_key, idx, document, summary = args

    entry = {
        "id": idx + 1,
        "context": document,
        "question": "What message do these pictures convey?",
        "answer": summary,
        "generated": None,
    }

    try:
        response = call_api(api_key, document, summary)
        if response:
            entry["generated"] = response
            return {"success": True, "entry": entry}
        else:
            return {"success": False, "idx": idx, "entry": entry}
    except Exception as e:
        print(f"Error processing sample {idx+1}: {str(e)}")
        return {"success": False, "idx": idx, "entry": entry, "error": str(e)}


def process_dataset_parallel(
    api_key,
    output_file="graph_rag_data.json",
    batch_size=10,
    max_samples=None,
    max_workers=10,
):
    train_documents, train_summarys = get_multi_news_data()

    if max_samples is not None:
        train_documents = train_documents[:max_samples]
        train_summarys = train_summarys[:max_samples]

    results = []
    failed_indices = []

    task_args = [
        (api_key, idx, doc, summ)
        for idx, (doc, summ) in enumerate(zip(train_documents, train_summarys))
    ]

    with tqdm.tqdm(total=len(task_args), desc="Processing samples") as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(process_sample, args): args[1] for args in task_args
            }

            for i, future in enumerate(concurrent.futures.as_completed(future_to_idx)):
                result = future.result()
                if result["success"]:
                    results.append(result["entry"])
                else:
                    failed_indices.append(result["idx"])

                pbar.update(1)

                if (i + 1) % batch_size == 0:
                    save_results(results, output_file)
                    print(f"Saved progress: {len(results)} examples processed")

    if failed_indices:
        print(f"Retrying {len(failed_indices)} failed requests...")
        retry_args = [
            (api_key, idx, train_documents[idx], train_summarys[idx])
            for idx in failed_indices
        ]

        with tqdm.tqdm(total=len(retry_args), desc="Retrying failed samples") as pbar:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                future_to_idx = {
                    executor.submit(process_sample, args): args[1]
                    for args in retry_args
                }

                for future in concurrent.futures.as_completed(future_to_idx):
                    result = future.result()
                    if result["success"]:
                        results.append(result["entry"])
                    else:
                        print(f"Failed to process example {result['idx']+1} again")

                    pbar.update(1)

    save_results(results, output_file)
    print(f"Processing complete. Total examples: {len(results)}")
    return results


def save_results(results, output_file):
    sorted_results = sorted(results, key=lambda x: x["id"])

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process dataset for GraphRAG using DeepSeek API"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        help="DeepSeek API key",
        default=os.environ.get("DEEPSEEK_API_KEY"),
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="Output JSON file path",
        default="graph_rag_data.json",
    )
    parser.add_argument(
        "--batch_size", type=int, help="Number of samples to save as batch", default=20
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum number of samples to process",
        default=2000,
    )
    parser.add_argument(
        "--max_workers", type=int, help="Maximum number of parallel workers", default=20
    )

    args = parser.parse_args()

    process_dataset_parallel(
        api_key=args.api_key,
        max_samples=args.max_samples,
        output_file=args.output_file,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
    )
