import argparse
from llama_index.core.utils import print_text
from llama_index.core import Settings
from typing import List
# from llama_index.core.indices.keyword_table.utils import extract_keywords_given_response
from llama_index.core.utils import globals_helper
from utils.llm_env import LLMEnv, EmbeddingEnv
from utils.timer import Timer
from utils.logger import Logger
from utils.base import extract_json_str
import json

from typing import Set
import re
from utils.prompt import llama3_keyword_synonyms_prompt_template


def expand_tokens_with_subtokens(tokens: Set[str]) -> Set[str]:
    """Get subtokens from a list of tokens., filtering for stopwords."""
    results = set()
    for token in tokens:
        results.add(token)
        sub_tokens = re.findall(r"\w+", token)
        if len(sub_tokens) > 1:
            results.update(
                {w
                 for w in sub_tokens if w not in globals_helper.stopwords})

    # print(f'tokens: {tokens}\nresults: {results}\n')
    # exit(-1)
    return results


def remove_edge_special_symbols(input_str):
    return re.sub(r'^[\W_]+|[\W_]+$', '', input_str)


def extract_keywords_given_response(response: str,
                                    lowercase: bool = True,
                                    start_token: str = "") -> Set[str]:
    """Extract keywords given the GPT-generated response.

    Used by keyword table indices.
    Parses <start_token>: <word1>, <word2>, ... into [word1, word2, ...]
    Raises exception if response doesn't start with <start_token>
    """
    results = []
    response = response.strip()  # Strip newlines from responses.
    response = response.lower()

    # print(f'start_token: {start_token}')
    # print_text(f'response: {response}\n', color='red')
    if start_token in response:
        # if response.startswith(start_token):
        pos = response.index(start_token) + len(start_token)
        response = response[pos:]
        response = response.strip()
        if '\n' in response:
            response = response[:response.index('\n')]
            print('\\n in response: ', response)
        response = remove_edge_special_symbols(response)
    # print_text(f'extract_keyword: {response}\n', color='red')
    else:
        return set()

    keywords = response.split(",")
    for k in keywords:
        rk = k
        if lowercase:
            rk = rk.lower()
        results.append(rk.strip())

    # if keyword consists of multiple words, split into subwords
    # (removing stopwords)
    return expand_tokens_with_subtokens(set(results))


class RAGEnv:

    def __init__(self, generate_llm: LLMEnv):
        self.generate_llm = generate_llm

    def generate(self, query, nodes, mode):
        response = self.generate_llm.generate(query=query,
                                              nodes=nodes,
                                              mode=mode)
        return response

    def set_timer(self, timer: Timer):
        pass

    def set_logger(self, logger: Logger):
        pass

    def __str__(self):
        pass


class GraphLLMEnv(RAGEnv):

    def __init__(self, generate_llm: LLMEnv, entity_llm: LLMEnv) -> None:

        super().__init__(generate_llm=generate_llm)

        self.entity_llm = entity_llm
        if 'llama3' in entity_llm.llm_model_name:
            self.keyword_prompt_template = llama3_keyword_synonyms_prompt_template
        else:
            self.keyword_prompt_template = self.entity_llm.keyword_extract_prompt_template

        self.synonym_prompt_template = self.entity_llm.synonym_expand_prompt_template

        print_text(f'generate_llm {generate_llm}, entity_llm {entity_llm}\n',
                   color='red')
        self.timer = Timer()

    def __str__(self):
        return f"{self.generate_llm} {self.entity_llm}"

    def set_timer(self, timer: Timer):
        self.generate_llm.set_timer(timer)
        self.entity_llm.set_timer(timer)
        self.timer = timer

    def set_logger(self, logger: Logger):
        self.generate_llm.set_logger(logger)
        self.entity_llm.set_logger(logger)

    # use llama3.1 model to extract keywords, json format
    def extract_keyword_json(self,
                             question,
                             max_keywords=5,
                             keyword_prompt_template=None):
        if not keyword_prompt_template:
            keyword_prompt_template = self.keyword_prompt_template
        prompt = keyword_prompt_template.format(max_keywords=max_keywords,
                                                question=question)

        retry = 3
        while retry > 0:
            try:
                import time
                retrieve_extract_entities_time = -time.time()
                output = self.entity_llm.complete(prompt, info='keyword_')
                output = extract_json_str(output)
                parsed_output = json.loads(output)
                assert 'Keywords' in parsed_output or 'Synonyms' in parsed_output
                keywords_list = parsed_output.get("Keywords", [])
                synonyms_list = [
                    synonym
                    for synonyms in parsed_output.get("Synonyms", {}).values()
                    for synonym in synonyms
                ]
                all_entities = set(keywords_list + synonyms_list)
                all_entities = [entity.capitalize() for entity in all_entities]
                # print_text(str(entities) + "\n", color='green')
                retrieve_extract_entities_time += time.time()
                self.timer.add('retrieve_extract_entities',
                               retrieve_extract_entities_time)
                print("Keywords:", keywords_list)
                print("Synonyms:", synonyms_list)
                # return expand_tokens_with_subtokens(set(all_entities))
                return all_entities
            except Exception as e:
                print(f"JSON format error: {e}")
                retry -= 1  # Decrement the retry counter
        self.timer.add('retrieve_extract_entities', 0)
        return []

    def extract_keyword(self, question, max_keywords=5):

        prompt = self.keyword_prompt_template.format(question=question,
                                                     max_keywords=max_keywords)

        import time
        retrieve_extract_entities_time = -time.time()
        response = self.entity_llm.complete(prompt, info='keyword_')

        keywords = extract_keywords_given_response(
            response,
            # start_token="KEYWORDS:",
            start_token="keywords:",
            lowercase=True,
        )
        keywords = [entity.capitalize() for entity in keywords]
        retrieve_extract_entities_time += time.time()
        self.timer.add('retrieve_extract_entities',
                       retrieve_extract_entities_time)

        return keywords

    def synonym_expand(self, keywords, max_keywords=5):
        question = ', '.join(keywords)
        prompt = self.synonym_prompt_template.format(question=question,
                                                     max_keywords=max_keywords)

        response = self.entity_llm.complete(prompt, info='synonym_')

        synonyms = extract_keywords_given_response(
            response,
            start_token="SYNONYMS:",
            lowercase=True,
        )

        return synonyms

    # use llama3.1 model, json output format
    def get_entities_without_synonmy_json(
        self,
        query_str: str,
        max_keywords=5,
        keyword_prompt_template=None,
    ) -> List[str]:
        """Get entities from query string."""

        # extract_keyword_time = -time.time()
        entities = self.extract_keyword_json(
            question=query_str,
            max_keywords=max_keywords,
            keyword_prompt_template=keyword_prompt_template)

        # extract_keyword_time += time.time()
        # print("keywordsss", keywrods)

        entities = [entity.capitalize() for entity in entities]
        print_text(str(entities) + "\n", color='green')
        return entities

    def get_entities_without_synonmy(self,
                                     query_str: str,
                                     max_keywords=5) -> List[str]:
        """Get entities from query string."""

        # extract_keyword_time = -time.time()
        entities = self.extract_keyword(question=query_str,
                                        max_keywords=max_keywords)
        # extract_keyword_time += time.time()
        # print("keywordsss", keywrods)

        entities = [entity.capitalize() for entity in entities]
        print_text(str(entities) + "\n", color='green')
        return entities

    def get_entities(self, query_str: str, max_keywords=5) -> List[str]:
        """Get entities from query string."""

        keywrods = self.extract_keyword(question=query_str,
                                        max_keywords=max_keywords)

        expanded_entities = self.synonym_expand(keywords=keywrods,
                                                max_keywords=max_keywords)
        entities = keywrods | expanded_entities
        entities = [entity.capitalize() for entity in entities]
        print_text(str(entities) + "\n", color='green')
        return entities


class VectorLLMEnv(RAGEnv):

    def __init__(self, generate_llm: LLMEnv,
                 embed_model: EmbeddingEnv) -> None:
        super().__init__(generate_llm=generate_llm)
        self.embed_model = embed_model
        Settings.embed_model = self.embed_model.embed_model

        # generate_llm.run_info.clear()

        print_text(f'generate_llm {generate_llm}, embed_model {embed_model}\n',
                   color='red')

    def __str__(self):
        return f"{self.generate_llm} {self.embed_model}"

    def set_timer(self, timer: Timer):
        self.generate_llm.set_timer(timer)
        # self.entity_llm.set_timer(timer)

    def set_logger(self, logger: Logger):
        self.generate_llm.set_logger(logger)
        # self.entity_llm.set_logger(logger)

    def get_embedding(self, question):
        embedding = self.embed_model.get_embedding(question)
        return embedding

    def get_embeddings(self, questions):
        embeddings = self.embed_model.get_embeddings(questions)
        return embeddings


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--llm',
        # choices=[
        #     'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
        #     'vicuna:7b', 'vicuna:13b'
        # ],
        default='llama3:8b',
        type=str,
        help='llm, e.g. (llama2:7b, llama2:13b...)',
        required=True)

    parser.add_argument(
        '--port',
        default=11434,
        type=int,
        help='ollama serve port',
    )

    parser.add_argument('--enable_reuse', action='store_true', help='')

    parser.add_argument('--enable_prefix', action='store_true', help='')

    args = parser.parse_args()
    print('args:', args)
