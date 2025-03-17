import argparse
import json
import os
import time

import tqdm
from datasets import load_dataset
from openai import OpenAI

dataset = load_dataset("alexfabbri/multi_news")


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
        ["start_entity", "first_relation", "middle_entity", "end_entity"]
    ]
}}
```

### Example:
**Entity Types:**
ORGANIZATION
COMPANY
CITY
STATE
COUNTRY
OTHER
PERSON
YEAR
MONTH
DAY
OTHER
QUANTITY
EVENT

**Predicates:**
FOUNDED_BY
HEADQUARTERED_IN
OPERATES_IN
OWNED_BY
ACQUIRED_BY
HAS_EMPLOYEE_COUNT
GENERATED_REVENUE
LISTED_ON
INCORPORATED
HAS_DIVISION
ALIAS
ANNOUNCED
HAS_QUANTITY
AS_OF


**Input:**
Walmart Inc. (formerly Wal-Mart Stores, Inc.) is an American multinational retail corporation that operates a chain of hypermarkets (also called supercenters), discount department stores, and grocery stores in the United States, headquartered in Bentonville, Arkansas.[10] The company was founded by brothers Sam and James "Bud" Walton in nearby Rogers, Arkansas in 1962 and incorporated under Delaware General Corporation Law on October 31, 1969. It also owns and operates Sam's Club retail warehouses.[11][12]

As of October 31, 2022, Walmart has 10,586 stores and clubs in 24 countries, operating under 46 different names.[2][3][4] The company operates under the name Walmart in the United States and Canada, as Walmart de México y Centroamérica in Mexico and Central America, and as Flipkart Wholesale in India.

**Output:**
```json
{{
"entities": {{
    "COMPANY": ["Walmart Inc.", "Sam's Club", "Flipkart Wholesale"],
    "PERSON": ["Sam Walton", "James 'Bud' Walton"],
    "COUNTRY": ["United States", "Canada", "Mexico", "Central America", "India"],
    "CITY": ["Bentonville", "Rogers"],
    "STATE": ["Arkansas"],
    "DATE": ["1962", "October 31, 1969", "October 31, 2022"],
    "ORGANIZATION": ["Delaware General Corporation Law"]
}},
"two_hop_relations": [
    ["Sam Walton", "FOUNDED_COMPANY_HEADQUARTERED_IN", "Bentonville, Arkansas"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_HEADQUARTERED_IN", "Bentonville, Arkansas"],
    ["Sam Walton", "FOUNDED_COMPANY_THAT_OWNS", "Sam's Club"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_THAT_OWNS", "Sam's Club"],
    ["Sam Walton", "FOUNDED_COMPANY_OPERATING_IN", "United States"],
    ["Sam Walton", "FOUNDED_COMPANY_OPERATING_IN", "Canada"],
    ["Sam Walton", "FOUNDED_COMPANY_OPERATING_IN", "Mexico"],
    ["Sam Walton", "FOUNDED_COMPANY_OPERATING_IN", "Central America"],
    ["Sam Walton", "FOUNDED_COMPANY_OPERATING_IN", "India"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_OPERATING_IN", "United States"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_OPERATING_IN", "Canada"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_OPERATING_IN", "Mexico"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_OPERATING_IN", "Central America"],
    ["James 'Bud' Walton", "FOUNDED_COMPANY_OPERATING_IN", "India"],
    ["Arkansas", "HAS_CITY_THAT_HEADQUARTERED", "Walmart Inc."],
    ["Bentonville, Arkansas", "HEADQUARTERS_OF_COMPANY_OPERATING_IN", "United States"],
    ["Bentonville, Arkansas", "HEADQUARTERS_OF_COMPANY_OPERATING_IN", "Canada"],
    ["Bentonville, Arkansas", "HEADQUARTERS_OF_COMPANY_OPERATING_IN", "Mexico"],
    ["Bentonville, Arkansas", "HEADQUARTERS_OF_COMPANY_OPERATING_IN", "Central America"],
    ["Bentonville, Arkansas", "HEADQUARTERS_OF_COMPANY_OPERATING_IN", "India"],
    ["Sam's Club", "OWNED_BY_COMPANY_FOUNDED_BY", "Sam Walton"],
    ["Sam's Club", "OWNED_BY_COMPANY_FOUNDED_BY", "James 'Bud' Walton"],
    ["Flipkart Wholesale", "OWNED_BY_COMPANY_FOUNDED_BY", "Sam Walton"],
    ["Flipkart Wholesale", "OWNED_BY_COMPANY_FOUNDED_BY", "James 'Bud' Walton"]
]
}}
```

### Task:
Your task is to perform Named Entity Recognition (NER) and knowledge graph triplet extraction on the text that follows below.

**Input:**
{context}

**Output:**
"""


def call_api(api_key, document):
    prompt = template.format(document=document)

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt},
        ],
        stream=False,
    )
    return response.choices[0].message.content


def process_dataset(api_key, output_file="graph_rag_data.json", batch_size=10):
    train_documents, train_summarys = get_multi_news_data()

    results = []
    failed_indices = []

    for idx, (document, summary) in enumerate(
        tqdm.tqdm(zip(train_documents, train_summarys), total=len(train_documents))
    ):
        entry = {
            "id": idx + 1,
            "context": document,
            "question": "What message do these pictures convey?",
            "answer": summary,
            "generated": None,
        }
        response = call_api(api_key, document)

        if response:
            entry["generated"] = response
            results.append(entry)

            if (idx + 1) % batch_size == 0:
                save_results(results, output_file)
                print(f"Saved progress: {len(results)} examples processed")
        else:
            failed_indices.append(idx)
            print(f"Failed to process example {idx+1}, will retry later")

        time.sleep(1)

    if failed_indices:
        print(f"Retrying {len(failed_indices)} failed requests...")
        for idx in failed_indices:
            document = train_documents[idx]
            summary = train_summarys[idx]

            entry = {
                "id": idx + 1,
                "context": document,
                "question": "What message do these pictures convey?",
                "answer": summary,
                "generated": None,
            }

            time.sleep(3)
            response = call_api(api_key, document)

            if response:
                entry["generated"] = response
                results.append(entry)
            else:
                print(f"Failed to process example {idx+1} again")

    save_results(results, output_file)
    print(f"Processing complete. Total examples: {len(results)}")
    return results


def save_results(results, output_file):
    sorted_results = sorted(results, key=lambda x: x["id"])

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    api_key = os.environ.get("DEEPSEEK_API_KEY")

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
        "--batch_size", type=int, help="Number of samples to save as batch", default=10
    )

    args = parser.parse_args()

    process_dataset(
        api_key=args.api_key,
        max_samples=args.max_samples,
        output_file=args.output_file,
        batch_size=args.batch_size,
    )
