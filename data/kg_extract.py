import os
import argparse
from utils.llm_env import OpenAIEnv, OllamaEnv
from utils.extract import TripletExtractor

from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core import KnowledgeGraphIndex

from llama_index.core.schema import MetadataMode
from llama_index.core.ingestion import run_transformations

from llama_index.core import (
    Document,
    Settings,
)

# import stanza
import json
from openie import StanfordOpenIE
from data.rgb_info import get_rgb_docs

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

    # all_triplets = set(tuple(triplet) for triplet in all_triplets)
    # all_triplets = [list(triplet) for triplet in all_triplets]

    with open(json_file, 'w', encoding='utf-8') as file:
        json.dump(all_triplets, file, ensure_ascii=False, indent=4)
        print(f'save {len(all_triplets)} triples to {json_file}.')

    with open(txt_file, 'w', encoding='utf-8') as file:
        for triplet in all_triplets:
            file.write(f"{triplet}\n")
        print(f'save {len(all_triplets)} triples to {txt_file}.')


def llm_kg_extract(
    llm_env,
    nodes,
    triplets_per_chunk=10,
    max_object_length: int = 128,
    verbose=False,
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

    return all_triplets


def rebel_kg_extract(
    nodes,
    extract_fn,
    verbose=False,
):
    all_triplets = []
    for i, n in enumerate(nodes):
        text = n.get_content(metadata_mode=MetadataMode.LLM)
        triplets = extract_fn(text)
        all_triplets += triplets
        print('triplets:\n', triplets)
        print(
            f'node: {i}/{len(nodes)}, triplets: {len(triplets)}/{len(all_triplets)}\n'
        )
    return all_triplets


# def stanza_kg_extract(
#     nodes,
#     verbose=False,
#     txt_file='./triplets/stanza.txt',
#     json_file='./triplets/stanza.json',
# ):
#     stanza.download('en')  # download English model
#     nlp = stanza.Pipeline('en')  # initialize English neural pipeline
#     doc = nlp(
#         "Barack Obama was born in Hawaii.")  # run annotation over a sentence
#     print(doc)
#     print(doc.entities)


# OpenIE: https://github.com/philipperemy/stanford-openie-python
def openie_kg_extract(
    nodes,
    verbose=False,
):
    # https://stanfordnlp.github.io/CoreNLP/openie.html#api
    # Default value of openie.affinity_probability_cap was 1/3.
    properties = {
        'openie.affinity_probability_cap': 1 / 3,
    }

    all_triplets = []

    with StanfordOpenIE(properties=properties) as client:
        text = 'Barack Obama was born in Hawaii. Richard Manning wrote this sentence.'

        # graph_image = 'graph.png'
        # client.generate_graphviz_graph(text, graph_image)
        # print('Graph generated: %s.' % graph_image)

        # with open('corpus/pg6130.txt', encoding='utf8') as r:
        #     corpus = r.read().replace('\n', ' ').replace('\r', '')

        # triples_corpus = client.annotate(corpus[0:5000])
        # print('Corpus: %s [...].' % corpus[0:80])
        # print('Found %s triples in the corpus.' % len(triples_corpus))

        for i, n in enumerate(nodes):
            text = n.get_content(metadata_mode=MetadataMode.LLM)
            text = text.replace('\n', ' ').replace('\r', '')

            triplets = []
            for triple in client.annotate(text):
                sub, rel, obj = triple['subject'], triple['relation'], triple[
                    'object']
                triplets.append([sub, rel, obj])
            all_triplets += triplets

            if verbose:
                print('triplets:\n', triplets)
            print(
                f'node: {i}/{len(nodes)}, triplets: {len(triplets)}/{len(all_triplets)}'
            )
    return all_triplets


def get_crag_task1_docs(data_file):
    instances = []
    with open(data_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'search_results' in data:
                search_results = data['search_results']
                for result in search_results:
                    snippet = result.get('page_snippet', '')
                    if snippet:  # 检查snippet是否为空
                        instances.append(snippet)

    alpha_count = sum([len(x) for x in instances])
    word_count = sum([len(x.split(' ')) for x in instances])
    print(
        f'text_list: {len(instances)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # build document for llamaindex
    crag_task1_docs = [Document(text=t) for t in instances]     
    return crag_task1_docs

def load_sentences(file_path):
    with open(file_path, 'r') as f:
        sentences = f.readlines()
    return [sentence.strip() for sentence in sentences]


def get_wiki_bio(data_dir):
    text_list = []
    current_chunk = []
    chunk_size = 500

    for subset in ['train', 'valid', 'test']:
        sent_file = os.path.join(data_dir, subset, f'{subset}.sent')
        sentences = load_sentences(sent_file)

        for sentence in sentences:
            current_chunk.append(sentence)
            if len(current_chunk) == chunk_size:
                long_sentence = ' '.join(current_chunk)
                text_list.append(long_sentence)
                current_chunk = []

    if current_chunk:
        long_sentence = ' '.join(current_chunk)
        text_list.append(long_sentence)

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(' ')) for x in text_list])
    print(
        f'text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # 构建文档对象
    rgb_docs = [Document(text=t) for t in text_list]
    return rgb_docs


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--extract',
                        choices=[
                            'rebel', 'openie', 'chatgpt', 'chatgpt',
                            'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b', 'vicuna:33b',
                            'llama3:8b'
                        ],
                        type=str,
                        default='llama3:8b',
                        help='extract model, e.g. (rebel, llm_models)')

    parser.add_argument(
        '--data',
        choices=[
            'test',
            'rgb',
            'crag_task1',
            'bio',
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
    parser.add_argument(
        '--device',
        type=str,
        default='cuda:0',
    )
    parser.add_argument(
        '--ollama_port',
        type=int,
        default=11434,
    )
    parser.add_argument(
        '--start',
        type=int,
        default=0,
    )
    parser.add_argument(
        '--end',
        type=int,
        default=1,
    )
    args = parser.parse_args()
    print(args)

    # setup the environments
    home_dir = os.path.expanduser("~")
    Settings.chunk_size = args.chunk_size
    Settings.chunk_overlap = args.chunk_overlap
    transformations = Settings.transformations
    print('chunk_size:', Settings.chunk_size, 'chunk_overlap:',
          Settings.chunk_overlap)

    docs = None

    # read data
    if args.data == 'test':
        wiki_pages = ["LeBron_James"]
        docs = get_wiki_docs(wiki_pages, verbose=True)
    elif args.data == 'rgb':
        data_file = os.path.join(home_dir, "rag-cache/data/rgb/en.json")
        docs = get_rgb_docs(data_file)
    elif args.data == 'bio':
        data_file = os.path.join(
            home_dir, "rag-cache/data/wiki-bio/wikipedia-biography-dataset")
        docs = get_wiki_bio(data_file)
    elif args.data == 'crag_task1':
        data_file = os.path.join(home_dir, "rag-cache/data/crag/task1/crag_task_1_v3.jsonl")
        docs = get_crag_task1_docs(data_file)
    else:
        raise NotImplementedError

    # trans the documents to nodes
    nodes = run_transformations(
        docs,  # type: ignore
        transformations,
        show_progress=True,
    )
    if args.end > len(nodes):
        args.end = len(nodes)
    nodes = nodes[args.start:args.end]

    print(f'docs: {len(docs)}, nodes: {len(nodes)}')

    save_kg_txt_path = os.path.join(
        home_dir,
        f"rag-cache/data/triplets/{args.data}_{args.extract}_#{args.start}_{args.end}.txt"
    )
    save_kg_json_path = os.path.join(
        home_dir,
        f"rag-cache/data/triplets/{args.data}_{args.extract}_#{args.start}_{args.end}.json"
    )

    print(
        f'save_kg_txt_path: {save_kg_txt_path}, save_kg_json_path: {save_kg_json_path}'
    )

    if args.extract == 'rebel':
        extractor = TripletExtractor(model=args.extract,
                                     verbose=True,
                                     device=args.device)
        extract_fn = extractor.extract_triplets
        all_triplets = rebel_kg_extract(nodes, extract_fn)
        save_kg(all_triplets, save_kg_txt_path, save_kg_json_path)
    elif args.extract == 'openie':
        all_triplets = openie_kg_extract(nodes)
        save_kg(all_triplets, save_kg_txt_path, save_kg_json_path)
    else:
        if args.extract == 'chatgpt':
            llm_env = OpenAIEnv()
        else:
            llm_env = OllamaEnv(llm_mode_name=args.extract,
                                timeout=60,
                                embed_batch_size=10,
                                port=args.ollama_port)

        all_triplets = llm_kg_extract(
            llm_env,
            nodes,
            triplets_per_chunk=10,
        )
        save_kg(all_triplets, save_kg_txt_path, save_kg_json_path)
