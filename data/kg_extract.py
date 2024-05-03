import argparse
from utils.llm_env import OpenAIEnv, OllamaEnv
from utils.extract import TripletExtractor

from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core import KnowledgeGraphIndex

from llama_index.core.schema import MetadataMode
from llama_index.core.ingestion import run_transformations

from llama_index.core import (
    Settings, )

import json

from llama_index.core.prompts.default_prompts import (
    DEFAULT_KG_TRIPLET_EXTRACT_PROMPT, )

kg_triple_extract_template = DEFAULT_KG_TRIPLET_EXTRACT_PROMPT


def get_wiki_docs(wiki_pages, verbose=False):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    if verbose:
        print(
            f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}'
        )
    return wiki_documents


def save_kg(all_triplets, txt_file, json_file):

    all_triplets = set(tuple(triplet) for triplet in all_triplets)
    all_triplets = [list(triplet) for triplet in all_triplets]

    with open(json_file, 'w', encoding='utf-8') as file:
        json.dump(all_triplets, file, ensure_ascii=False, indent=4)
        print(f'save {len(all_triplets)} triples to {json_file}.')

    with open(txt_file, 'w', encoding='utf-8') as file:
        for triplet in all_triplets:
            file.write(f"{triplet}\n")
        print(f'save {len(all_triplets)} triples to {txt_file}.')


def rebel_kg_extract(
    nodes,
    extract_fn,
    verbose=False,
    txt_file='./triplets/rebel.txt',
    json_file='./triplets/rebel.json',
):
    all_triplets = []
    for i, n in enumerate(nodes):
        text = n.get_content(metadata_mode=MetadataMode.LLM)
        triplets = extract_fn(text)
        all_triplets += triplets
        print('triplets:\n', triplets)
        print(
            f'node: {i}/{len(nodes)}, triplets: {len(triplets)}/{len(all_triplets)}'
        )
    save_kg(all_triplets, txt_file, json_file)


def llm_kg_extract(
    llm_env,
    nodes,
    triplets_per_chunk=10,
    max_object_length: int = 128,
    verbose=False,
    txt_file='./triplets/llm.txt',
    json_file='./triplets/llm.json',
):
    global kg_triple_extract_template
    print(triplets_per_chunk)
    kg_triple_extract_template = (kg_triple_extract_template.partial_format(
        max_knowledge_triplets=triplets_per_chunk))

    llm = llm_env.llm

    all_triplets = []

    for i, n in enumerate(nodes):
        text = n.get_content(metadata_mode=MetadataMode.LLM)
        # triplets = kg_index._extract_triplets(text)

        response = llm.predict(
            kg_triple_extract_template,
            text=text,
            verbose=verbose,
        )
        # print('response:', response)
        triplets = KnowledgeGraphIndex._parse_triplet_response(
            response,
            max_length=max_object_length,
        )
        all_triplets += triplets
        print('triplets:\n', triplets)
        print(
            f'node: {i}/{len(nodes)}, triplets: {len(triplets)}/{len(all_triplets)}'
        )

    save_kg(all_triplets, txt_file, json_file)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--extract',
                        choices=[
                            'rebel', 'chatgpt', 'chatgpt', 'llama2:7b',
                            'llama2:13b', 'llama2:70b', 'vicuna:7b',
                            'vicuna:13b', 'vicuna:33b', 'llama3:8b'
                        ],
                        type=str,
                        default='llama3:8b',
                        help='extract model, e.g. (rebel, llm_models)')

    args = parser.parse_args()
    print(args)

    wiki_pages = ["LeBron_James"]
    docs = get_wiki_docs(wiki_pages, verbose=True)

    Settings.chunk_size = 512
    Settings.chunk_overlap = 20
    transformations = Settings.transformations
    print('chunk_size:', Settings.chunk_size, 'chunk_overlap:',
          Settings.chunk_overlap)

    nodes = run_transformations(
        docs,  # type: ignore
        transformations,
        show_progress=True,
    )

    print(f'docs: {len(docs)}, nodes: {len(nodes)}')

    if args.extract == 'rebel':
        extractor = TripletExtractor(model=args.extract, verbose=True)
        extract_fn = extractor.extract_triplets
        rebel_kg_extract(nodes[:10], extract_fn)

    else:
        if args.extract == 'chatgpt':
            llm_env = OpenAIEnv()
        else:
            llm_env = OllamaEnv(llm_mode_name=args.extract,
                                timeout=60,
                                embed_batch_size=10)
        txt_file = f'./triplets/{args.extract}.txt'
        json_file = f'./triplets/{args.extract}.json'
        llm_kg_extract(llm_env,
                       nodes,
                       triplets_per_chunk=10,
                       txt_file=txt_file,
                       json_file=json_file)
