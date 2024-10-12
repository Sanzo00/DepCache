# from langchain_ollama import ChatOllama, OllamaEmbeddings
# from langchain.document_loaders import PyPDFLoader
# from itext2kg import iText2KG
# from langchain_community.embeddings import HuggingFaceBgeEmbeddings
# from pydantic import BaseModel, Field
import os
import re
import json
import time
import argparse
from tqdm import tqdm
from typing import List, Dict
from data.rgb_info import get_rgb_docs
from utils.llm_env import OllamaEnv
from utils.logger import Logger
from utils.timer import Timer
from utils.base import get_date_now, create_dir
from llama_index.core.ingestion import run_transformations
from llama_index.core import (
    Document,
    Settings,
)
from llama_index.core.schema import MetadataMode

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


def llm_extract(llm, context):
    retry = 3
    while retry > 0:
        try:
            output = llm.complete(prompt_template_str.format(context=context))
            output = extract_json_str(output)
            parsed_output = json.loads(output)
            assert 'entities' in parsed_output and 'triplets' in parsed_output
            return parsed_output
        except Exception as e:
            print(f"JSON format error: {e}")
            retry -= 1  # Decrement the retry counter
    return output


def extract_triplets(llm, dataset, nodes, pid, start, end):

    nodes = nodes[start:end]
    print(f"process [{start}:{end}] texts...")

    create_dir(f'./logs/{dataset}')
    logger = Logger(
        log_name=f'./logs/{dataset}/build_kg_{pid}-{get_date_now()}.json')

    timer = Timer()

    for i, node in enumerate(tqdm(nodes, desc="Building KG")):
        time.sleep(1)

        with timer.timing(f"doc_{start+i}_extract"):
            text = node.get_content(metadata_mode=MetadataMode.LLM)
            output = llm_extract(llm, context=text)

        if isinstance(output, str):
            logger.add(f'doc_{start+i}_text', None)
            logger.add(f'doc_{start+i}_entity', None)
            logger.add(f'doc_{start+i}_triplet', None)
            continue

        entity_label = {}
        if isinstance(output['entities'], List):
            for entities in output['entities']:
                for entity_type, names in entities.items():
                    for name in names:
                        if not isinstance(name, str) or not isinstance(
                                entity_type, str):
                            continue
                        entity_label[
                            name.capitalize()] = entity_type.capitalize()

        else:
            assert isinstance(output['entities'], Dict)
            for entity_type, names in output['entities'].items():
                for name in names:
                    if not isinstance(name, str) or not isinstance(
                            entity_type, str):
                        continue
                    entity_label[name.capitalize()] = entity_type.capitalize()

        logger.update(timer.duration_dict)
        logger.save()

        triplets = [[
            phrase.capitalize() if isinstance(phrase, str) else phrase
            for phrase in triplet
        ] for triplet in output['triplets']]

        logger.add(f'doc_{start+i}_text', text)
        logger.add(f'doc_{start+i}_entity', entity_label)
        logger.add(f'doc_{start+i}_triplet', triplets)

    logger.update(timer.duration_dict)
    logger.save()


def extract_json_str(text: str) -> str:
    """Extract JSON string from text."""
    # NOTE: this regex parsing is taken from langchain.output_parsers.pydantic
    match = re.search(r"\{.*\}", text.strip(),
                      re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract json string from output: {text}")
    return match.group()


def read_govreport_data(report_data_path):
    # read arxiv data
    text_list = []
    with open(report_data_path, 'r') as f:
        data_set = json.load(f)

    for instance in data_set:
        text_list.append(instance['source'])

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(' ')) for x in text_list])
    print(
        f'text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # build do1cument for llamaindex
    report_docs = [Document(text=t) for t in text_list]
    print(f'all_report_docs: {len(report_docs)}')
    return report_docs


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description=
        "Process some entities and triplets for knowledge extraction.")

    parser.add_argument('--llm',
                        choices=[
                            'rebel', 'openie', 'chatgpt', 'chatgpt',
                            'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b', 'vicuna:33b',
                            'llama3:8b', 'llama3.1:70b'
                        ],
                        type=str,
                        default='llama3.1:70b',
                        help='llm model.')

    parser.add_argument(
        '--data',
        choices=[
            'test', 'rgb', 'crag_task1', 'bio', 'report', 'multihop',
            'dragonball', "raldata", "integrationrgb"
        ],
        type=str,
        required=True,
        # default='test',
        help='process dataset')

    parser.add_argument(
        '--chunk_size',
        type=int,
        default=512,
    )
    parser.add_argument(
        '--chunk_overlap',
        type=int,
        default=20,
    )

    parser.add_argument('--pid',
                        type=int,
                        required=True,
                        help='Specify the process ID for tracking.')

    parser.add_argument('--start',
                        type=int,
                        required=True,
                        help='document start position.')

    parser.add_argument('--end',
                        type=int,
                        required=True,
                        help='document end position.')

    args = parser.parse_args()
    print(args)

    home_dir = os.path.expanduser("~")
    Settings.chunk_size = args.chunk_size
    Settings.chunk_overlap = args.chunk_overlap
    transformations = Settings.transformations
    print('chunk_size:', Settings.chunk_size, 'chunk_overlap:',
          Settings.chunk_overlap)

    docs = None

    if args.data == 'integrationrgb':
        data_file = '/home/hdd/dataset/rag-data/rgb/en_int.json'
        docs = get_rgb_docs(data_file)
    elif args.data == 'report':
        report_data_path = "/home/hdd/dataset/rag-data/summary/usgovreport_data.json"
        docs = read_govreport_data(report_data_path)
    else:
        raise NotImplementedError

    nodes = run_transformations(
        docs,  # type: ignore
        transformations,
        show_progress=True,
    )

    print(f'docs: {len(docs)}, nodes: {len(nodes)}')

    # exit(0)

    llm = OllamaEnv(args.llm, port=11434 + args.pid)

    extract_triplets(llm, args.data, nodes, args.pid, args.start, args.end)
