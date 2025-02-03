# from langchain_ollama import ChatOllama, OllamaEmbeddings
# from langchain.document_loaders import PyPDFLoader
# from itext2kg import iText2KG
# from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# from pydantic import BaseModel, Field
# from typing import Union
# import os
# import time
# from typing import Literal, List
import argparse
import json
import os
import re
from typing import Literal

# import openai
from llama_index.core.utils import print_text  # noqa
from openai import OpenAI
from tqdm import tqdm

from data.rgb_info import get_rgb_questions_answer_docs
from data.tqa_2wiki_info import get_tqa_2wiki_train_instances
from data.tqa_info import get_tqa_train_instances  # noqa
from utils import file_exist, read_json, save_to_json

# from typing import List, Dict
# from utils.logger import Logger
# from utils.timer import Timer
# from utils.base import get_date_now, create_dir
# from llama_index.core.ingestion import run_transformations
# from llama_index.core import (
#     Document,
#     Settings,
# )
# from llama_index.core.schema import MetadataMode
# from typing import Optional, List
# from openai_extractor.gpt_extract_triplets import OpenAIExtractor

prompt_template_str = """
#### Process
**Identify Named Entities**: Extract entities based on the given entity types, ensuring they appear in the order they are mentioned in the text.
**Establish Triplets**: Form triples with reference to the provided predicates, again in the order they appear in the text.

Your final response should follow this format:

**Output:**
```json
{{
    "entities": # type: Dict
    {{
        "Entity Type": ["entity_name"]
    }},
    "triplets": # type: List
    [
        ["subject", "predicate", "object"]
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
"triplets": [
    ["Walmart Inc.", "FOUNDED_BY", "Sam Walton"],
    ["Walmart Inc.", "FOUNDED_BY", "James 'Bud' Walton"],
    ["Walmart Inc.", "HEADQUARTERED_IN", "Bentonville, Arkansas"],
    ["Walmart Inc.", "FOUNDED_IN", "1962"],
    ["Walmart Inc.", "INCORPORATED", "October 31, 1969"],
    ["Sam Walton", "FOUNDED", "Walmart Inc."],
    ["James \"Bud\" Walton", "CO-FOUNDED", "Walmart Inc."],
    ["Walmart Inc.", "OWNS", "Sam's Club"],
    ["Flipkart Wholesale", "OWNED_BY", "Walmart Inc."],
    ["Walmart Inc.", "OPERATES_IN", "United States"],
    ["Walmart Inc.", "OPERATES_IN", "Canada"],
    ["Walmart Inc.", "OPERATES_IN", "Mexico"],
    ["Walmart Inc.", "OPERATES_IN", "Central America"],
    ["Walmart Inc.", "OPERATES_IN", "India"]
]
}}
```

### Task:
Your task is to perform Named Entity Recognition (NER) and knowledge graph triplet extraction on the text that follows below.

**Input:**
{context}

**Output:**
"""

prompt_extract_triplest_str_wo_weici = """
#### Process
**Establish Triplets**: Extract triples from the provided context in the order they appear in the text. Each triple must follow the format: `["Subject Entity", "Relation", "Object Entity"]`. When constructing triples, avoid using pronouns (e.g., it, she, they, this game, this song) as Subject Entity or Object Entity. Instead, resolve pronouns based on the context and replace them with explicit entities. Additionally, the “Relation” should have a specific and clear semantic meaning to clearly reflect the connection between the subject entity and the object entity.  If the context provides time-related, number-related, or location-specific information, ensure it is included in the triples for completeness.

Your final response should follow this format:

**Output:**
```json
{{
    "triplets": # type: List
    [
        ["subject", "predicate", "object"]
    ],
}}
```

### Example:

**Input:**
The 2022 and 2023 Citrus Bowl showcased exciting matchups, with the Iowa Hawkeyes defeating the Kentucky Wildcats 20–17 in 2022, and the Purdue Boilermakers dominating the Tennessee Volunteers 63–7 in 2023.

Walmart Inc. (formerly Wal-Mart Stores, Inc.) is an American multinational retail corporation that operates a chain of hypermarkets (also called supercenters), discount department stores, and grocery stores in the United States, headquartered in Bentonville, Arkansas.[10] The company was founded by brothers Sam and James "Bud" Walton in nearby Rogers, Arkansas in 1962 and incorporated under Delaware General Corporation Law on October 31, 1969. It also owns and operates Sam's Club retail warehouses.[11][12]

As of October 31, 2022, Walmart has 10,586 stores and clubs in 24 countries, operating under 46 different names.[2][3][4] The company operates under the name Walmart in the United States and Canada, as Walmart de México y Centroamérica in Mexico and Central America, and as Flipkart Wholesale in India.

The 2022 Kentucky Derby took place on Saturday, May 7, 2022, at Churchill Downs in Louisville, Kentucky. It was the 148th running of the Kentucky Derby, ...

**Output:**
```json
{{
"triplets": [
  ["2022 Citrus Bowl", "featured", "an exciting matchup"],
  ["2023 Citrus Bowl", "featured", "an exciting matchup"],
  ["Iowa Hawkeyes", "defeated with a score of 20-17", "Kentucky Wildcats"],
  ["Iowa Hawkeyes", "won", "2022 Citrus Bowl"],
  ["Purdue Boilermakers", "defeated with a score of 63-7", "Tennessee Volunteers"],
  ["Purdue Boilermakers", "won", "2023 Citrus Bowl"]
  ["Walmart Inc.", "is", "an American multinational retail corporation"],
  ["Walmart Inc.", "operates", "a series of large supermarkets"],
  ["Walmart Inc.", "operates", "discount department stores"],
  ["Walmart Inc.", "operates", "grocery stores in the United States"],
  ["Walmart Inc.", "is headquartered in", "Bentonville, Arkansas"],
  ["Walmart Inc.", "was founded by", "Sam Walton"],
  ["Walmart Inc.", "was founded by", "James 'Bud' Walton"],
  ["Walmart Inc.", "place of founding is", "Rogers, Arkansas"],
  ["Walmart Inc.", "time of founding is", "1962"],
  ["Walmart Inc.", "was incorporated under the", "Delaware General Corporation Law"],
  ["Walmart Inc.", "was incorporated on", "October 31, 1969"],
  ["Walmart Inc.", "owns and operates", "Sam's Club retail warehouses"]
  ["Walmart", "has as of October 31, 2022", "10,586 stores and clubs"],
  ["Walmart", "as of October 31 2022 has stores and clubs in", "24 countries"],
  ["Walmart", "as of October 31 2022 operates under", "46 different names"],
  ["Walmart", "operates under the name", "Walmart in the United States"],
  ["Walmart", "operates under the name", "Walmart in Canada"],
  ["Walmart", "operates under the name", "Walmart de México y Centroamérica in Mexico"],
  ["Walmart", "operates under the name", "Walmart de México y Centroamérica in Central America"],
  ["Walmart", "operates under the name", "Flipkart Wholesale in India"]
  ["The 2022 Kentucky Derby", "took place on", "Saturday, May 7, 2022"],
  ["The 2022 Kentucky Derby", "took place at", "Churchill Downs"],
  ["Churchill Downs", "is located in", "Louisville, Kentucky"],
  ["The 2022 Kentucky Derby", "was the", "148th running of the Kentucky Derby"]
]
}}
```

### Task:
Your task is to perform knowledge graph triplet extraction on the following text.

**Input:**
{context}

**Output:**
"""

prompt_extract_triplest_str = """
#### Process
**Establish Triplets**: Form triples with reference to the provided predicates, again in the order they appear in the text. Each triplet follows this format: `["Subject Entity", "Relation", "Object Entity"]`.

Your final response should follow this format:

**Output:**
```json
{{
    "triplets": # type: List
    [
        ["subject", "predicate", "object"]
    ],
}}
```

### Example:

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

The 2022 Kentucky Derby took place on Saturday, May 7, 2022, at Churchill Downs in Louisville, Kentucky. It was the 148th running of the Kentucky Derby, ...

**Output:**
```json
{{
"triplets": [
    ["Walmart Inc.", "FOUNDED_BY", "Sam Walton"],
    ["Walmart Inc.", "FOUNDED_BY", "James 'Bud' Walton"],
    ["Walmart Inc.", "HEADQUARTERED_IN", "Bentonville, Arkansas"],
    ["Walmart Inc.", "FOUNDED_IN", "1962"],
    ["Walmart Inc.", "INCORPORATED", "October 31, 1969"],
    ["Sam Walton", "FOUNDED", "Walmart Inc."],
    ["James \"Bud\" Walton", "CO-FOUNDED", "Walmart Inc."],
    ["Walmart Inc.", "OWNS", "Sam's Club"],
    ["Flipkart Wholesale", "OWNED_BY", "Walmart Inc."],
    ["Walmart Inc.", "OPERATES_IN", "United States"],
    ["Walmart Inc.", "OPERATES_IN", "Canada"],
    ["Walmart Inc.", "OPERATES_IN", "Mexico"],
    ["Walmart Inc.", "OPERATES_IN", "Central America"],
    ["Walmart Inc.", "OPERATES_IN", "India"]
    ["2022 Kentucky Derby", "TOOK_PLACE_ON", "Saturday, May 7, 2022"],
    ["2022 Kentucky Derby", "TOOK_PLACE_AT", "Churchill Downs"],
    ["Churchill Downs", "LOCATED_IN", "Louisville, Kentucky"],
    ["2022 Kentucky Derby", "IS", "the 148th running of the Kentucky Derby"]
]
}}
```

### Task:
Your task is to perform knowledge graph triplet extraction on the text that follows below.

**Input:**
{context}

**Output:**
"""

alignment_prompt = """
#### Task

Perform **Entity Alignment** and **Relation Alignment** across all collections of triplets provided in the nested list. Ensure that identical entities and relationships are standardized consistently across the entire input, not just within individual collections.

- **Entity Alignment**: Identify and merge different expressions of the same entity. Ensure all variations of an entity are unified into a single, standardized name.
- **Relation Alignment**: Identify and merge different expressions of the same relationship. Ensure all variations of a relationship are unified into a single, standardized form.

**Input Format**:
The input is a nested list, where each sub-list is a collection of triplets. Each triplet follows this format:
`["Subject Entity", "Relation", "Object Entity"]`

Example **Input**:
[
    [
        ["International Business Machines Corporation",
            "headquartered_in", "New York"],
        ["IBM", "based_in", "New York"],
        ["International Business Machines Corporation", "owns", "Red Hat"]
    ],
    [
        ["IBM", "acquired", "Red Hat"],
        ["IBM", "has_location", "Armonk"]
    ]
]


**Expected Output Format**:
- Each collection has aligned entities and relationships, ensuring consistency across all collections.
- All variations of the same **entity** are unified into a single standardized name across all collections.
- All variations of the same **relationship** are unified into a single standardized form across all collections.
- **The number of triplets in the output must match the number in the input, and the order of triplets in the output must align exactly with the order in the input.**
- Ensure that the output is **valid JSON** format.

Example **Output**:
```json
{{
"aligned_triplets": [
    [
        ["IBM", "headquartered_in", "New York"],
        ["IBM", "headquartered_in", "New York"],
        ["IBM", "owns", "Red Hat"]
    ],
    [
        ["IBM", "owns", "Red Hat"],
        ["IBM", "has_location", "Armonk"]
    ]
]
}}
```


### Task Instructions:
1. Identify different expressions for the same entity (e.g., "IBM" and "International Business Machines Corporation") across all collections, and standardize them to one name.
2. Identify different expressions of the same relationship (e.g., "headquartered_in" and "based_in") across all collections, and standardize them to one form.
3. Return the aligned result as a **valid JSON object** with the key `aligned_triplets` containing the aligned triplets, ensuring entities and relationships are consistent across all collections
4. **The output must exactly match the input in terms of the number and order of triplets**. Provide only the final aligned result—no explanation or analysis.

**Input**:
{input_data}

**Output**:
"""

home_dir = os.path.expanduser("~")


class OpenAIExtractor:

    def __init__(self, config_path=f"{home_dir}/rag-cache/depattn/openai_config.json"):

        # initial OpenAI configuration
        self.config = self._load_config(config_path)
        self.api_key = self.config.get("api_key")
        self.base_url = self.config.get("base_url", "https://api.openai.com/v1")
        self.model = self.config.get("model", "gpt-3.5-turbo")

        # openai.api_key = self.api_key
        # openai.base_url = self.base_url
        # self.client = openai

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def _load_config(self, config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file {config_path} not found")
        except json.JSONDecodeError:
            raise ValueError(f"Config file {config_path} has invalid format")

    def get_triplets(self, context, temperature=0):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt_extract_triplest_str_wo_weici.format(
                            context=context
                        ),
                        # prompt_extract_triplest_str.format(context=context)
                    }
                ],
                temperature=temperature,
            )
            response = response.choices[0].message.content
            return response.strip()
        except Exception as e:
            print(f"Error in OpenAI API call: {e}")
            return None

    def align_entity_relation(self, context, temperature=0):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": alignment_prompt.format(input_data=context),
                    }
                ],
                temperature=temperature,
            )
            response = response.choices[0].message.content
            return self.get_pasrse_output(response.strip(), field="aligned_triplets")
        except Exception as e:
            print(f"Error in OpenAI API call: {e}")
            return None

    def get_pasrse_output(
        self, output_str, field=Literal["aligned_triplets", "keywords"]
    ):
        retry = 3
        while retry > 0:
            try:
                output_data = json.loads(extract_json_str(output_str))
                assert field in output_data
                if field == "aligned_triplets":
                    aligned_triplets = output_data[field]
                    capitalized_triplets = [
                        [
                            [
                                (
                                    phrase.capitalize()
                                    if isinstance(phrase, str)
                                    else phrase
                                )
                                for phrase in triplet
                            ]
                            for triplet in each_item
                        ]
                        for each_item in aligned_triplets
                    ]
                    return capitalized_triplets
                elif field == "keywords":
                    keywords = output_data[field]
                    assert isinstance(keywords, list)
                    return keywords
                    # print("Converted output to list:")
                    # print(output_data)
                    # print(type(output_data))
            except json.JSONDecodeError as e:
                print(output_str)
                print("Failed to decode JSON:", e)
                retry -= 1

    def get_align_output(self, output_str):
        retry = 3
        while retry > 0:
            try:
                output_data = json.loads(extract_json_str(output_str))
                assert "aligned_triplets" in output_data
                aligned_triplets = output_data["aligned_triplets"]
                capitalized_triplets = [
                    [
                        [
                            phrase.capitalize() if isinstance(phrase, str) else phrase
                            for phrase in triplet
                        ]
                        for triplet in each_item
                    ]
                    for each_item in aligned_triplets
                ]
                return capitalized_triplets
                # print("Converted output to list:")
                # print(output_data)
                # print(type(output_data))
            except json.JSONDecodeError as e:
                print(output_str)
                print("Failed to decode JSON:", e)
                retry -= 1


def llm_extract(llm, context):
    retry = 3
    while retry > 0:
        try:
            output = llm.get_triplets(context)
            output = extract_json_str(output)
            parsed_output = json.loads(output)
            # assert 'entities' in parsed_output and 'triplets' in parsed_output
            assert "triplets" in parsed_output
            if len(parsed_output["triplets"]) == 0:
                retry -= 1
                continue
            return parsed_output
        except Exception as e:
            print(f"JSON format error: {e}")
            retry -= 1  # Decrement the retry counter
    return None


####
# 1. 先抽取三元组对于每个文本块
# 2. 实体消除和实体对齐
# 3. 输出处理好的文件（添加到原始qa文件里  context_triplets:）

# def find_matching_triplets(context_value, extract_triplets):
#     for triplet_item in extract_triplets:
#         if triplet_item["text"] == context_value:
#             return triplet_item["triplets"]
#     raise ValueError(f"{context_value}  not exist")

# def extract_triplets(llm, doc):

#     return triplets


def extract_json_str(text: str) -> str:
    """Extract JSON string from text."""
    # NOTE: this regex parsing is taken from langchain.output_parsers.pydantic
    match = re.search(r"\{.*\}", text.strip(), re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract json string from output: {text}")
    return match.group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Process some entities and triplets for knowledge extraction."
    )

    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)

    args = parser.parse_args()

    print(args)

    llm = OpenAIExtractor()

    # questions, answers, documents = get_tqa_train_instances(
    #     num_samples=args.num)

    # questions, answers, documents = get_tqa_2wiki_train_instances()
    questions, answers, documents = get_rgb_questions_answer_docs("en_refine")

    if args.end == -1:
        args.end = len(questions)

    questions = questions[args.start : args.end]
    answers = answers[args.start : args.end]
    documents = documents[args.start : args.end]

    # log_path = f'./tqa_2wiki_triplets{args.start}-{args.end}.json'
    log_path = f"./rgb_refine_triplets{args.start}-{args.end}.json"

    triplet_data = {}
    if file_exist(log_path):
        triplet_data = read_json(log_path)
    for q, a, docs in tqdm(
        zip(questions, answers, documents),
        desc="extract triplets",
        total=len(questions),
    ):
        triplets_list = []
        if q in triplet_data:
            print(q[:10], "is alrealy processed!")
            continue

        for i, d in enumerate(docs):
            output = llm_extract(llm, context=d)
            if output is None:
                continue

            triplets = [
                [
                    phrase.capitalize() if isinstance(phrase, str) else phrase
                    for phrase in triplet
                ]
                for triplet in output["triplets"]
            ]

            # print("doc:", d)
            # print('triplets:', triplets)
            print(f"doc_{i} extract {len(triplets)} triplets.")
            triplets_list.append(triplets)
        triplet_num = sum([len(tris) for tris in triplets_list])

        if triplet_num == 0:
            continue

        print(f"doc: {len(docs)} extract {triplet_num} triplets.")
        triplet_data[q] = triplets_list
        save_to_json(log_path, triplet_data)
        print()
