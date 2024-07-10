import os
import tiktoken
from llama_index.llms.openai import OpenAI
from llama_index.core.utils import print_text
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import (
    # ServiceContext,
    Settings, )
# import json

from llama_index.core.base.response.schema import (
    RESPONSE_TYPE,
    # PydanticResponse,
    Response,
    # StreamingResponse,
)
from llama_index.core.schema import (
    # BaseNode,
    MetadataMode,
    NodeWithScore,
    QueryBundle,
)
# from llama_index.core.settings import (
# callback_manager_from_settings_or_context,
# llm_from_settings_or_context,
# prompt_helper_from_settings_or_context,
# )

# from llama_index.core.indices.prompt_helper import PromptHelper
# from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from typing import List
from llama_index.llms.ollama import Ollama

import time
import argparse
import numpy as np

from transformers import AutoTokenizer

from utils.prompt import (
    # command_keyword_extract_prompt,
    # command_synonym_expand_prompt,
    # llama_keyword_extract_prompt,
    # llama_synonym_expand_prompt,
    llama_keyword_extract_prompt_template,
    llama_synonym_expand_prompt_template,
    command_keyword_extract_prompt_template,
    command_synonym_expand_prompt_template,
    gemma_keyword_extract_prompt_template,
    gemma_synonym_expand_prompt_template,
    generate_same_question_prompt_template,
    # command_summarize_prompt,
    # command_summarize_prompt_template,
    llama_QA_prompt_template,
    llama_QA_prompt_graph_template,
    llama_QA_system_prompt,
    llama_QA_system_prompt_graph,
)

from llama_index.core.indices.keyword_table.utils import (
    extract_keywords_given_response, )


def parse_vllm_metrics(metrics, verbose=False):
    arrival_time = metrics.arrival_time
    first_scheduled_time = metrics.first_scheduled_time
    first_token_time = metrics.first_token_time
    finished_time = metrics.finished_time
    last_token_time = metrics.last_token_time
    time_in_queue = metrics.time_in_queue

    ttft_time = first_token_time - first_scheduled_time
    generate_time = finished_time - first_scheduled_time
    wait_scheduled_time = first_scheduled_time - arrival_time

    if verbose:
        print_text(
            f"generate_time: {generate_time:.5f}s, ttft_time: {ttft_time:.5f}s, wait_scheduled_time: {wait_scheduled_time:.5f}s, time_in_queue: {time_in_queue:.5f}s, last-first time: {last_token_time - first_scheduled_time}\n",
            color='red')

    return ttft_time, generate_time, wait_scheduled_time


EMBEDD_DIMS = {
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "text-embedding-ada-002": 1536,
}


class EmbeddingEnv:

    def __init__(self,
                 embed_name="BAAI/bge-large-en-v1.5",
                 embed_batch_size=20,
                 device="cuda:0"):
        self.embed_name = embed_name
        self.embed_batch_size = embed_batch_size

        if 'BAAI' in embed_name:
            print(f"use huggingface embedding {embed_name}")
            self.embed_model = HuggingFaceEmbedding(
                model_name=embed_name,
                embed_batch_size=embed_batch_size,
                device=device)
        else:
            print(f"use openai embedding {embed_name}")
            self.embed_model = OpenAIEmbedding(
                model=embed_name, embed_batch_size=embed_batch_size)

    def get_embedding(self, query_str):
        embedding = self.embed_model.get_text_embedding(query_str)
        return embedding

    def get_embeddings(self, query_str_list):
        embeddings = self.embed_model._get_text_embeddings(query_str_list)
        return embeddings

    def calculate_similarity(self, query1, query2):
        # 获取两个查询的嵌入向量
        embedding1 = self.embed_model.get_embedding(query1)
        embedding2 = self.embed_model.get_embedding(query2)

        # 计算向量的点积
        dot_product = np.dot(embedding1, embedding2)

        # 计算向量的欧几里得范数（长度）
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        # 计算余弦相似度
        similarity = dot_product / (norm1 * norm2)

        similarity_rounded = round(similarity, 6)

        return similarity_rounded


class EmbedCache:

    def __init__(self,
                 db_name='EmbedCache',
                 embed_name="BAAI/bge-large-en-v1.5",
                 verbose=False):
        from database.milvus import MilvusDB
        self.embed_model = EmbeddingEnv(embed_name=embed_name)
        self.cache = MilvusDB(db_name,
                              1024,
                              overwrite=True,
                              metric='COSINE',
                              verbose=False)
        self.cache.create(consistency_level="Session")
        self.verbose = verbose
        #   "Strong"
        #   Bounded
        #   Eventually
        #   "Session"

    def get_embedding(self, query):
        time_cost = -time.time()
        ret = self.embed_model.get_embedding(query)
        time_cost += time.time()
        if self.verbose:
            print(f"EmbedCache embedding cost {time_cost:.3f}s.")
        return ret

    def search(self, query_embedding, limit=3):
        time_cost = -time.time()
        ids, distances = self.cache.search([query_embedding], limit=limit)
        time_cost += time.time()
        if self.verbose:
            print(f"EmbedCache search embedding cost {time_cost:.3f}s.")
        return (ids, distances)

    def insert(self, id, query_embedding):
        time_cost = -time.time()
        self.cache.insert([[id], [query_embedding]])
        time_cost += time.time()
        if self.verbose:
            print(f"EmbedCache insert embedding cost {time_cost:.3f}s.")


class ReuseCache:

    def __init__(self, block_size=16, similary_threshold=0.8, verbose=False):
        self.store_reuse_meta = {}
        self.kg_seqs = {}
        self.questions = {}
        self.similary_question_cache = EmbedCache(verbose=True)
        self.id_token_offset_to_kgseq = {}
        self.similary_threshold = similary_threshold
        self.verbose = verbose
        self.debug_overlap_info = {}
        self.block_size = block_size

    def update_reuse_blocks(self, id, reuse_kg_seq_blocks):
        if reuse_kg_seq_blocks is None:
            return

        if self.verbose:
            print_text("reuse_kg_seq_blocks {reuse_kg_seq_blocks}",
                       color='red')

        reuse_meta = {}
        for (token_hash, token_pos, token_len, blocks) in reuse_kg_seq_blocks:
            token_offset = (token_pos, token_len)
            kg_seq = self.id_token_offset_to_kgseq[id][token_offset]
            reuse_meta[kg_seq] = (token_hash, token_offset, blocks)
        self.store_reuse_meta[id] = reuse_meta

    def get_blocks_to_copy_with_offset(self, question, id, kg_seqs):
        embedding = self.similary_question_cache.get_embedding(question)
        ids, distances = self.similary_question_cache.search(embedding,
                                                             limit=1)
        self.similary_question_cache.insert(id=id, query_embedding=embedding)

        if len(ids) == 0 or len(distances) == 0:
            return None

        # print_text(f"ids: {ids}, distances: {distances}\n", color='red')
        similary_id, similary_distance = ids[0], distances[0]

        simiary_question_kg_seqs = self.kg_seqs[similary_id]
        overlap_kg_seqs = set(kg_seqs) & set(simiary_question_kg_seqs)
        # diff_kg_seqs = set(kg_seqs) - set(simiary_question_kg_seqs)
        overlap_rate = len(overlap_kg_seqs) / len(kg_seqs)
        # assert len(overlap_kg_seqs) + len(diff_kg_seqs) == len(kg_seqs)

        self.debug_overlap_info[id] = (similary_id, similary_distance,
                                       overlap_rate)

        if self.verbose:
            print_text(f"current question: {question}\n", color='red')
            print_text(
                f"similarly question: {self.questions[similary_id]}, similarity {similary_distance:.3f}\n",
                color='red')
            print_text(
                f"overlap_kg_seqs: {len(overlap_kg_seqs)}, {overlap_rate:.2%}\n",
                color='red')

        # if overlap_rate >= 0.8:
        if overlap_rate < self.similary_threshold:
            return None

        # new_kg_seqs_order = list(overlap_kg_seqs) + list(diff_kg_seqs)

        # reuse_blocks = []
        curr = 0
        block_copy_info = []
        for kg_seq in overlap_kg_seqs:
            token_hash, token_offset, blocks = self.store_reuse_meta[
                similary_id][kg_seq]
            token_pos, token_len = token_offset
            check_token_num = 0
            for block in blocks:
                num_tokens = block.num_hashed_tokens
                block_copy_info.append([curr, curr + num_tokens, block])
                curr += num_tokens
                check_token_num += num_tokens
            assert check_token_num == token_len
        reuse_token_num = curr

        # delete lass unfilled block
        exceeded_token_num = reuse_token_num % self.block_size
        if self.verbose:
            print_text(
                f"reuse_token_num {reuse_token_num} execeed_token_num {exceeded_token_num}",
                color="red")

        while exceeded_token_num > 0 and len(block_copy_info) > 0:
            start, end, block = block_copy_info.pop()
            # logger.info("pop block %s start %s end %s", block, start, end)
            last_block_num = end - start
            if last_block_num <= exceeded_token_num:
                exceeded_token_num -= last_block_num
            else:
                block_copy_info.append(
                    [start, end - exceeded_token_num, block])
                exceeded_token_num = 0
        reuse_token_num -= reuse_token_num % self.block_size

        blocks_to_copy_with_offset = []
        for start, end, src_block in block_copy_info:
            src_block_num = src_block.block_number
            token_len = end - start

            start_block_num = start // self.block_size
            start_offset = start % self.block_size
            write_len = min(self.block_size - start_offset, token_len)

            blocks_to_copy_with_offset.append(
                (src_block_num, start_block_num, 0, start_offset, write_len))

            if write_len < token_len:
                last_write_len = token_len - write_len
                end_block_num = end // self.block_size
                ###### for check
                end_offset = end % self.block_size
                assert end_block_num != start_block_num
                assert last_write_len == end_offset
                ######
                blocks_to_copy_with_offset.append(
                    (src_block_num, end_block_num, write_len, 0,
                     last_write_len))

        if self.verbose:
            print_text(
                f"reuse: blocks_to_copy_with_offset {blocks_to_copy_with_offset}",
                color='red')
        return blocks_to_copy_with_offset

    def update_info(self, id, kg_seqs, question, kg_seq_token_offset):
        self.kg_seqs[id] = kg_seqs
        self.questions[id] = question

        token_offset_to_kgseq = {}
        for kg_seq, token_offset in zip(kg_seqs, kg_seq_token_offset):
            token_offset_to_kgseq[tuple(token_offset)] = kg_seq
        self.id_token_offset_to_kgseq[id] = token_offset_to_kgseq


class LLMEnv:

    def __init__(self,
                 llm_mode_name="llama2:7b",
                 llm_embed_name="BAAI/bge-large-en-v1.5",
                 chunk_size=512,
                 chunk_overlap=20,
                 embed_batch_size=20,
                 device='cuda:0',
                 verbose=False):
        os.environ["OPENAI_API_BASE"] = "https://one.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://key.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://cd.aiskt.com/v1"
        os.environ[
            "OPENAI_API_KEY"] = "sk-yPHzp8gYWXwXEykh0684DfA8230f4c519dA8C1784808E5C7"

        self.token_counter = TokenCountingHandler(
            tokenizer=tiktoken.encoding_for_model("gpt-3.5-turbo").encode,
            verbose=verbose,
        )
        Settings.callback_manager = CallbackManager([self.token_counter])
        self.callback_manager = Settings.callback_manager

        self.llm_mode_name = llm_mode_name
        self.all_run_info = {}

        # self.prompt_helper = PromptHelper()

        if 'llama' in llm_mode_name:
            # self.keyword_extract_prompt = llama_keyword_extract_prompt
            # self.synonym_expand_prompt = llama_synonym_expand_prompt
            # self.command_summarize_prompt_graph_template = command_summarize_prompt_graph_template
            self.keyword_extract_prompt_template = llama_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = llama_synonym_expand_prompt_template
            self.QA_graph_prompt_template = llama_QA_prompt_graph_template
            self.QA_prompt_template = llama_QA_prompt_template
            self.QA_graph_system_prompt = llama_QA_system_prompt_graph
            self.QA_system_prompt = llama_QA_system_prompt

        elif 'gemma' in llm_mode_name and 'instruct' in llm_mode_name:
            self.keyword_extract_prompt_template = gemma_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = gemma_synonym_expand_prompt_template
        elif 'command' in llm_mode_name:
            self.keyword_extract_prompt_template = command_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = command_synonym_expand_prompt_template
        else:
            self.keyword_extract_prompt_template = None
            self.synonym_expand_prompt_template = None

        self.embed_model = EmbeddingEnv(llm_embed_name)
        Settings.embed_model = self.embed_model.embed_model

        if llm_embed_name not in EMBEDD_DIMS.keys():
            raise NotImplementedError('embed model not support!')
        self.dim = EMBEDD_DIMS[llm_embed_name]

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

    def upadte_chunk_size(self, chunk_size):
        self.chunk_size = chunk_size

    def upadte_chunk_overlap(self, chunk_overlap):
        self.chunk_overlap = chunk_overlap

    def complete(self, prompt: str):
        pass

    def clear_token_counter(self):
        self.token_counter.reset_counts()

    def print_token_info(self):
        print_text(
            f"\nEmbedding Tokens: {self.token_counter.total_embedding_token_count}\n"
            f"LLM Prompt Tokens: {self.token_counter.prompt_llm_token_count}\n"
            f"LLM Completion Tokens: {self.token_counter.completion_llm_token_count}\n"
            f"Total LLM Token Count: {self.token_counter.total_llm_token_count}\n",
            color='red')

    def update_run_info(self, **kv_args):
        for k, v in kv_args.items():
            if k not in self.all_run_info:
                self.all_run_info[k] = []
            self.all_run_info[k].append(v)

    def extract_keyword(self, question, max_keywords=5):

        prompt = self.keyword_extract_prompt_template.format(
            question=question, max_keywords=max_keywords)

        # response = self.complete(prompt)
        response = self.get_entities_llm.complete(prompt)

        keywords = extract_keywords_given_response(
            response.text,
            start_token="KEYWORDS:",
            lowercase=True,
        )

        print_text(prompt, color='yellow')
        print_text(response.text + '\n', color='green')
        # print('llm_mode_name', self.llm_mode_name)
        if 'vllm_' not in self.llm_mode_name:
            total, load, prefill, generate, _, _ = self.generation_time(
                response, verbose=True)

        return keywords

    def synonym_expand(self, keywords, max_keywords=5):
        question = ', '.join(keywords)
        prompt = self.synonym_expand_prompt_template.format(
            question=question, max_keywords=max_keywords)

        # response = self.complete(prompt)
        response = self.get_entities_llm.complete(prompt)

        synonyms = extract_keywords_given_response(
            response.text,
            start_token="SYNONYMS:",
            lowercase=True,
        )

        print_text(prompt, color='yellow')
        print_text(response.text + '\n', color='green')
        if 'vllm_' not in self.llm_mode_name:
            total, load, prefill, generate, _, _ = self.generation_time(
                response, verbose=True)
        return synonyms

    def get_entities(self, query_str: str, max_keywords=5) -> List[str]:
        """Get entities from query string."""

        extract_keyword_time = -time.time()
        keywrods = self.extract_keyword(question=query_str,
                                        max_keywords=max_keywords)
        print("keywordsss", keywrods)
        extract_keyword_time += time.time()

        generate_synonmys_time = -time.time()
        expanded_entities = self.synonym_expand(keywords=keywrods,
                                                max_keywords=max_keywords)
        generate_synonmys_time += time.time()
        print("expanded_entitiess", expanded_entities)

        print_text(
            f'extract_keyword: {extract_keyword_time:.3f}, generate_synonmys: {generate_synonmys_time:.3f}\n',
            color='red')

        entities = keywrods | expanded_entities
        entities = [entity.capitalize() for entity in entities]
        print_text(str(entities) + "\n", color='green')
        return entities

    def synthesize_generate(self, query, nodes: List[NodeWithScore],
                            mode) -> RESPONSE_TYPE:

        if len(nodes) == 0:
            return Response("Empty Response")

        if isinstance(query, str):
            query = QueryBundle(query_str=query)
        text_chunks = [
            n.node.get_content(metadata_mode=MetadataMode.LLM) for n in nodes
        ]
        # print(f"text_chunks:{text_chunks}")
        context = '\n\n'.join(text_chunks)
        # print(context)
        # combine_text = ""

        if mode == "VectorRAG":
            prompt = self.QA_prompt_template.format(query=query,
                                                    context=context)
        elif mode == "GraphRAG" or mode == "HybridRAG":
            prompt = self.QA_graph_prompt_template.format(context=context,
                                                          query=query)

        response = self.complete(prompt)
        print_text(f"{prompt}\n", color='yellow')
        print_text(f"{response}\n", color='green')

        return response.text

    def generate_same_question(self,
                               question="Why did the Lakers take Bronny?",
                               verbose=False):
        prompt = generate_same_question_prompt_template.format(
            question=question)
        response = self.complete(prompt).text

        tag_word = 'Similar Question:'
        if tag_word in response:
            pos = response.find(tag_word) + len(tag_word)
            parse_question = response[pos:].strip()
        else:
            parse_question = ""

        if verbose:
            print_text(f'{prompt}\n', color='yellow')
            print_text(f'{response}\n', color='green')
            print_text(f'{parse_question!r}\n', color='red')
        return parse_question


class OpenAIEnv(LLMEnv):

    def __init__(self,
                 llm_mode_name="gpt-3.5-turbo",
                 llm_embed_name="text-embedding-ada-002",
                 chunk_size=512,
                 chunk_overlap=20,
                 embed_batch_size=500,
                 verbose=False):

        super().__init__()

        # os.environ["OPENAI_API_BASE"] = "https://one.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://key.aiskt.com/v1"
        os.environ["OPENAI_API_BASE"] = "https://cd.aiskt.com/v1"
        os.environ[
            "OPENAI_API_KEY"] = "sk-yPHzp8gYWXwXEykh0684DfA8230f4c519dA8C1784808E5C7"

        Settings.llm = OpenAI(temperature=0, model=llm_mode_name)
        Settings.embed_model = OpenAIEmbedding(
            model=llm_embed_name, embed_batch_size=embed_batch_size)

        self.llm = Settings.llm
        self.dim = 1536

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap


class OllamaEnv(LLMEnv):

    def __init__(self,
                 llm_mode_name="llama2:7b",
                 llm_embed_name="BAAI/bge-large-en-v1.5",
                 chunk_size=512,
                 chunk_overlap=20,
                 embed_batch_size=20,
                 device='cuda:0',
                 timeout=100,
                 port=11434,
                 verbose=False):

        super().__init__(llm_mode_name=llm_mode_name,
                         llm_embed_name=llm_embed_name,
                         chunk_size=chunk_size,
                         chunk_overlap=chunk_overlap,
                         embed_batch_size=embed_batch_size,
                         device=device,
                         verbose=verbose)

        base_url = f"http://localhost:{port}"
        Settings.llm = Ollama(model=llm_mode_name,
                              request_timeout=timeout,
                              base_url=base_url)

        self.llm = Settings.llm
        self.get_entities_llm = self.llm

        self.chunk_size = Settings.chunk_size
        self.chunk_overlap = Settings.chunk_overlap

        # self.service_context = ServiceContext.from_defaults(
        #     llm=self.llm,
        #     chunk_size=self.chunk_size,
        #     chunk_overlap=self.chunk_overlap,
        #     callback_manager=self.callback_manager)

        # self.prompt_helper = prompt_helper_from_settings_or_context(
        #     Settings, self.service_context)
        response = self.complete('who are you?')
        print_text(f"\ntest llm model:\n {response}\n", color='red')

    def complete(self, prompt, generate=False):
        response = self.llm.complete(prompt)
        if generate:
            total_time, load_time, prefill_time, generate_time, prompt_len, generate_len = self.parse_response_time(
                response)

            self.update_run_info(total_time=total_time,
                                 load_time=load_time,
                                 prefill_time=prefill_time,
                                 generate_time=generate_time,
                                 prompt_len=prompt_len,
                                 generate_len=generate_len)
        return response.text

    def parse_response_time(self, response, verbose=False):
        # total_duration: time spent generating the response
        total_time = response.raw['total_duration'] / 1e9 * 1000

        # load_duration: time spent in nanoseconds loading the model
        load_time = response.raw['load_duration'] / 1e9 * 1000

        # (prefill): prompt_eval_duration: time spent in nanoseconds evaluating the prompt
        prefill_time = response.raw['prompt_eval_duration'] / 1e9 * 1000

        # (generation): eval_duration: time in nanoseconds spent generating the response
        generate_time = response.raw['eval_duration'] / 1e9 * 1000

        # prompt_eval_count: number of tokens in the prompt
        prompt_len = response.raw['prompt_eval_count']

        # eval_count: number of tokens in the response
        generate_len = response.raw['eval_count']

        # print(f'total_duration: {total_duration:.3f}ms, load_duration: {load_duration:.3f}ms, prompt_eval_duration: {prompt_eval_duration:.3f}ms, eval_duration: {eval_duration:.3f}ms')
        if verbose:
            print_text(
                f'total_duration: {total_time:.3f}ms, load, prompt, eval: ({load_time:.3f}, {prefill_time:.3f}, {generate_time:.3f})ms\n',
                color='red')
            print_text(
                f'prompt_eval_count: {prompt_len} tokens, eval_count: {generate_len} tokens\n',
                color='red')

            # print(total_duration, prompt_eval_duration + eval_duration + load_time)

        return (total_time, load_time, prefill_time, generate_time, prompt_len,
                generate_len)


class VllmEnv(LLMEnv):

    def __init__(self,
                 llm_mode_name="llama2:7b",
                 llm_embed_name="BAAI/bge-large-en-v1.5",
                 chunk_size=512,
                 chunk_overlap=20,
                 embed_batch_size=20,
                 device='cuda:0',
                 tensor_parallel=1,
                 memory_utilization=0.8,
                 max_tokens=2048,
                 enable_prefix=False,
                 enable_reuse=False,
                 cuda_visible_devices="0",
                 logging_level="WARN",
                 similary_threshold=0.5,
                 timeout=100,
                 port=11434,
                 verbose=False):

        self.id = 0
        self.enable_reuse = enable_reuse
        self.enable_prefix = enable_prefix
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        os.environ["VLLM_LOGGING_LEVEL"] = logging_level
        # os.environ["VLLM_LOGGING_LEVEL"] = 'INFO'

        super().__init__(llm_mode_name=llm_mode_name,
                         llm_embed_name=llm_embed_name,
                         chunk_size=chunk_size,
                         chunk_overlap=chunk_overlap,
                         embed_batch_size=embed_batch_size,
                         device=device,
                         verbose=verbose)

        VLLM_MODEL_PATH = {
            "vllm_llama2:7b": '/home/hdd/model/LLama-2-7b-chat-hf',
            "vllm_llama2:13b": '/home/hdd/model/LLama-2-13b-chat-hf',
            "vllm_llama2:70b": '/home/hdd/model/Llama-2-70b-chat-hf',
        }

        assert llm_mode_name in VLLM_MODEL_PATH.keys(
        ), f'llm model {llm_mode_name} not support!'
        assert llm_embed_name in EMBEDD_DIMS.keys(
        ), f'embed model {llm_embed_name} not support!'

        vllm_mode_name = VLLM_MODEL_PATH[llm_mode_name]

        self.dim = EMBEDD_DIMS[llm_embed_name]

        from vllm import LLM, SamplingParams

        self.sampling_params = SamplingParams(
            temperature=0,
            top_p=0.95,
            max_tokens=100,
        )

        self.llm = LLM(
            model=vllm_mode_name,
            tensor_parallel_size=tensor_parallel,
            gpu_memory_utilization=0.8,
            tokenizer_mode='auto',
            enable_prefix_caching=enable_prefix,
            # enable_reuse=True,
            enable_reuse=enable_reuse,
        )
        Settings.llm = self.llm

        base_url = "http://localhost:11434"
        self.get_entities_llm = Ollama(model="llama2:13b",
                                       request_timeout=100,
                                       base_url=base_url)

        # block_manager = llm.llm_engine.scheduler.block_manager
        # block_size = block_manager.block_size

        self.reuse_cache = ReuseCache(block_size=16,
                                      similary_threshold=similary_threshold)
        self.tokenizer = AutoTokenizer.from_pretrained(vllm_mode_name)

        self.chunk_size = Settings.chunk_size
        self.chunk_overlap = Settings.chunk_overlap

    def complete(self, prompt, reuse_meta=None, generate=False):

        outputs = self.llm.generate(prompts=prompt,
                                    sampling_params=self.sampling_params,
                                    prompt_token_ids=None,
                                    reuse_meta=reuse_meta)

        response = outputs[0].outputs[0].text
        # response = CompletionResponse(text=response)
        if generate:
            metrics = outputs[0].metrics
            prefill_time, generate_time, wait_scheduled_time = parse_vllm_metrics(
                metrics)
            self.update_run_info(prefill_time=prefill_time,
                                 generate_time=generate_time,
                                 wait_scheduled_time=wait_scheduled_time)
        return response

    def run_store_task(self):
        # return self.llm.run_store_task()
        return self.llm.llm_engine.run_store_task()

    def synthesize_generate(self, query, nodes: List[NodeWithScore],
                            mode) -> RESPONSE_TYPE:

        print_text("Use VLLMEnv synthesize_generation function\n", color='red')

        if len(nodes) == 0:
            return Response("Empty Response")

        if isinstance(query, str):
            query = QueryBundle(query_str=query)
        text_chunks = [
            n.node.get_content(metadata_mode=MetadataMode.LLM) for n in nodes
        ]
        # print(f"text_chunks:{text_chunks}")

        kg_seqs_str = text_chunks[0]

        text_chunks[0] = text_chunks[0] + ', '

        context = '\n\n'.join(text_chunks)

        if mode == "VectorRAG":
            prompt = self.QA_prompt_template.format(query=query,
                                                    context=context)

            response = self.complete(prompt, generate=True)

        elif mode == "GraphRAG" or mode == "HybridRAG":
            # for i, text in enumerate(text_chunks):
            #     combine_text = combine_text + text
            prompt = self.QA_graph_prompt_template.format(context=context,
                                                          query=query)

            reuse_seq_token_offset, reuse_seqs = self.get_kg_seq_token_offset(
                prompt=prompt, kg_seqs_str=kg_seqs_str)

            self.reuse_cache.update_info(self.id, reuse_seqs, query,
                                         reuse_seq_token_offset)
            blocks_to_copy_with_offset = self.reuse_cache.get_blocks_to_copy_with_offset(
                query, self.id, reuse_seqs)

            reuse_meta = {
                'kg_seq_token_offset': reuse_seq_token_offset,
                'blocks_to_copy_with_offset': blocks_to_copy_with_offset,
            }

            response = self.complete(prompt=prompt,
                                     reuse_meta=reuse_meta,
                                     generate=True)

            reuse_kg_seq_blocks = self.run_store_task()
            self.reuse_cache.update_reuse_blocks(self.id, reuse_kg_seq_blocks)

        else:
            raise NotImplementedError(f'{mode} not support!')

        print_text(f"{prompt}\n", color='yellow')
        print_text(f"{response}\n", color='green')

        self.id += 1
        return response

    def encode(self, text, special=True):
        return self.tokenizer.encode(text, add_special_tokens=special)

    def decode(self, text):
        return self.tokenizer.decode(text)

    # TODO (sanzo): separate system_prompt_token_offset from kg_seq_token_offset
    def get_kg_seq_token_offset(self, prompt, kg_seqs_str):
        prompt_token = self.encode(prompt)

        system_prompt = self.QA_graph_system_prompt
        system_prompt_token = self.encode(system_prompt, special=True)
        system_prompt_token_offset = (0, len(system_prompt_token))

        kg_seqs = [seq + ',' for seq in kg_seqs_str.split(', ')]

        kg_seqs_token_offset = []
        curr = len(system_prompt_token)

        for kg_seq in kg_seqs:
            kg_seq_token = self.encode(kg_seq, special=False)
            kg_seq_token_len = len(kg_seq_token)

            assert prompt_token[
                curr:curr +
                kg_seq_token_len] == kg_seq_token, f"kg_seq_token: {kg_seq_token}\nprompt_token: {prompt_token[curr : curr + kg_seq_token_len]}"

            kg_seqs_token_offset.append((curr, kg_seq_token_len))
            curr += kg_seq_token_len

        reuse_seq_token_offset = [system_prompt_token_offset
                                  ] + kg_seqs_token_offset

        reuse_seqs = [system_prompt] + kg_seqs

        return reuse_seq_token_offset, reuse_seqs


def test_ollama_generate_time(llm_env, num):  # enable_prefix_caching=True,
    # enable_reuse=True,
    llm_env.clear_token_counter()
    all_times = []
    for i in range(0, num):
        time_cost = -time.time()
        response = llm_env.complete("who are you? tell me about a love story.")
        time_cost += time.time()
        all_times.append(time_cost)
        print(f'query {i} cost {time_cost:.2f}')
        print(f'response: {response}')
    print('all_times:', all_times)
    print(f'time_cost: {np.average(all_times):.2f}({np.var(all_times):.2f})')
    llm_env.print_token_info()


def test_ollama_response(llm_env):
    time_start = time.time()
    # response = llm_env.complete("who are you? tell me about a love story.")

    response = llm_env.complete("""
        Ah, a love story! *smiles* I am LLaMA, an AI assistant developed by Meta AI that can understand and respond to human input in a conversational manner. I'm here to help you with any questions or topics you'd like to discuss, including love stories! 💖

        what the length of this passge?
                                        
    """)
    print(type(response))

    print(response.text)

    print(type(response.raw))
    print(response.raw.keys())

    # total_duration: time spent generating the response
    total_duration = response.raw['total_duration'] / 1e9 * 1000

    # load_duration: time spent in nanoseconds loading the model
    load_duration = response.raw['load_duration'] / 1e9 * 1000

    # prompt_eval_count: number of tokens in the prompt
    prompt_eval_count = response.raw['prompt_eval_count']

    # prompt_eval_duration: time spent in nanoseconds evaluating the prompt
    prompt_eval_duration = response.raw['prompt_eval_duration'] / 1e9 * 1000

    # eval_count: number of tokens in the response
    eval_count = response.raw['eval_count']

    # eval_duration: time in nanoseconds spent generating the response
    eval_duration = response.raw['eval_duration'] / 1e9 * 1000

    # print(f'total_duration: {total_duration:.3f}ms, load_duration: {load_duration:.3f}ms, prompt_eval_duration: {prompt_eval_duration:.3f}ms, eval_duration: {eval_duration:.3f}ms')
    print(
        f'total_duration: {total_duration:.3f}ms, load, prompt, eval: ({load_duration:.3f}, {prompt_eval_duration:.3f}, {eval_duration:.3f})ms'
    )

    print(total_duration, prompt_eval_duration + eval_duration + load_duration)

    print(
        f'prompt_eval_count: {prompt_eval_count} tokens, eval_count: {eval_count} tokens'
    )
    time_end = time.time()

    print(f'time: {time_end - time_start: .3f}')


def test_get_entities():
    question = 'tell me about sanzo'
    keywrods = llm_env.extract_keyword(question=question, max_keywords=5)
    synonyms = llm_env.synonym_expand(keywords=keywrods, max_keywords=5)
    print(type(synonyms))

    entities = llm_env.get_entities(query_str=question, max_keywords=5)
    print(entities)


def test_generate_same_question():

    questions = [
        'How much did Avatar: The Way of Water earn in its debut weekend at U.S.?',
        'When was the Final Fantasy Pixel Remaster Series be released on Nintendo Switch?',
        'What movie won the Oscar for Best Animated Film in 2023?',
        'Who discovered asteroid 2022 YG?',
        'Which team won the Peach Bowl 2022?',
        'Which team won the 2023 Desert Hockey Classic?',
        'What is the price of Microsoft 365 Basic per month?',
    ]

    for question in questions:
        same_quesion = llm_env.generate_same_question(question=question,
                                                      verbose=True)
        print("same_question: ", same_quesion)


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

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    elif 'vllm_' in args.llm:
        llm_env = VllmEnv(llm_mode_name=args.llm,
                          max_tokens=10,
                          tensor_parallel=1,
                          enable_reuse=args.enable_reuse,
                          enable_prefix=args.enable_prefix,
                          cuda_visible_devices='3')
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm, port=args.port)

    # test_ollama_generate_time(llm_env, 3)
    # test_get_entities()
    test_ollama_response(llm_env)

    # test_vllm_env()
