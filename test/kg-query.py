import logging
import sys

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv, OllamaEnv
import argparse

from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever
from llama_index.core.utils import print_text

# create response synthesizer
from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers import ResponseMode

from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType


def get_wiki_docs(wiki_pages):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    logging.info(
        f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}'
    )
    return wiki_documents


# NOTE: the keyword extraction for queries can be the same as
# the one used to build the index, but here we tune it to see if performance is better.
keyword_extract_prompt = (
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
    # "Only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "{question}\n"
    "---------------------\n"
    "KEYWORDS: ")
keyword_extract_prompt_template = PromptTemplate(
    keyword_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

synonym_expand_prompt = (
    "Generate synonyms or possible form of keywords up to {max_keywords} in total,"
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n"
    "SYNONYMS: ")

# synonym_expand_prompt = (
#     "Some keywords is provided below. Given the keywords, generate synonyms or possible form of keywords up to {max_keywords} in total.\n"
#     "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
#     "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <keywords>'\n"
#     "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
#     "---------------------\n"
#     "Example:\n"
#     "KEYWORDS: transformer, deep learning, Google, multi-head attention mechanism, paper\n"
#     "SYNONYMS: transformers, neural networks, Alphabet Inc., multi-head attention model, publication\n"
#     # "KEYWORDS: ChatGPT, generative AI, prompts, humanlike, images\n"
#     # "SYNONYMS: ChatGPT, generative artificial intelligence, inputs, lifelike, visuals\n"
#     "---------------------\n"
#     "KEYWORDS: {question}\n"
#     "SYNONYMS:\n"
# )

synonym_expand_prompt_template = PromptTemplate(
    synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)


def query(openai_env, question, query_engines, engine_names):
    print_text(f'\nquestion: {question}\n', color='yellow')
    if not isinstance(query_engines, list):
        query_engines = [query_engines]
    if not isinstance(engine_names, list):
        engine_names = [engine_names]

    query_answer = []
    for engine, name in zip(query_engines, engine_names):
        openai_env.clear_token_counter()
        answer = engine.query(question)
        print_text(f'{name}: {answer}', color='blue')
        openai_env.print_token_info()
        query_answer.append(answer)
        print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b', 'vicuna:33b'
                        ],
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    parser.add_argument('--db', type=str, required=True, help='database name')

    args = parser.parse_args()
    print(args)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm, timeout=200)

    ##### NebulaGraph
    nebula_space_name = args.db
    nebula_db = NebulaDB(nebula_space_name, './database/nebula.log')
    # nebula_db.clear()
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()

    ##### Milvus
    milvus_collection_name = args.db
    milvus_dim = 1536
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         log_file='./database/milvus.log')

    milvus_db.show_all_collections()
    milvus_db.show_collections_stats()

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=False,
        entity_extract_template=keyword_extract_prompt_template,
        synonym_expand_template=synonym_expand_prompt_template,
        clean_kg_sequences_fn=nebula_db.clean_kg_sequences,
    )
    kg_query_engine = RetrieverQueryEngine.from_args(graph_rag_retriever)

    response_synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.TREE_SUMMARIZE)

    question = "Tell me about Lebron James?"

    # question = "What are the major achievements and honors in LeBron James' career, including details about the teams he has played for, and how his playing style and leadership have influenced his teams?"

    # question = "Throughout LeBron James' career, which other NBA stars did he form significant partnerships with? Provide specific information about the achievements and events during these collaborations."

    # question = "Describe the major individual awards LeBron James has achieved in his career, and specify the seasons in which he received these awards."

    # question = "Compare LeBron James' performance with the Miami Heat and Los Angeles Lakers, considering the differences in scoring numbers, leadership, and contributions to the team."

    # question = "Please provide a detailed comparison of LeBron James' career performance with the Miami Heat and the Los Angeles Lakers, including his average statistics, awards and achievements, as well as his leadership and contributions to both teams."

    query(llm_env, question, kg_query_engine, 'kg_query')
