import argparse
import json
import os
import re
import time
from typing import List

import numpy as np
import tiktoken
from llama_index.core import Settings  # ServiceContext,
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler

# from llama_index.core.base.response.schema import (
#     # RESPONSE_TYPE,
#     # PydanticResponse,
#     # Response,
#     # StreamingResponse,
# )
from llama_index.core.schema import MetadataMode  # BaseNode,; QueryBundle,
from llama_index.core.schema import NodeWithScore
from llama_index.core.utils import print_text
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.ollama import Ollama
from openai import OpenAI

# from llama_index.llms.openai import OpenAI
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (  # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM,
)

import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.entrypoints.engine import Engine
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    get_date_now,
    read_json,
    save_to_json,
)
from utils.logger import Logger
from utils.prompt import (  # command_keyword_extract_prompt,; command_synonym_expand_prompt,; llama_keyword_extract_prompt,; llama_synonym_expand_prompt,; command_keyword_extract_prompt_template,; command_synonym_expand_prompt_template,; command_summarize_prompt,; command_summarize_prompt_template,; llama_QA_system_prompt_graph,
    gemma_keyword_extract_prompt_template,
    gemma_synonym_expand_prompt_template,
    generate_similary_question_prompt_template,
    llama_keyword_extract_prompt_template,
    llama_QA_graph_prompt_template,
    llama_QA_prompt_template,
    llama_QA_system_prompt,
    llama_synonym_expand_prompt_template,
)
from utils.timer import Timer

home_dir = os.path.expanduser("~")

# import json


def parse_vllm_metrics(metrics, verbose=False):
    arrival_time = metrics.arrival_time
    first_scheduled_time = metrics.first_scheduled_time
    first_token_time = metrics.first_token_time
    finished_time = metrics.finished_time
    last_token_time = metrics.last_token_time
    time_in_queue = metrics.time_in_queue

    ttft_time = first_token_time - first_scheduled_time
    decode_time = finished_time - first_token_time
    generate_time = finished_time - first_scheduled_time
    wait_scheduled_time = first_scheduled_time - arrival_time

    if verbose:
        print_text(
            f"generate_time: {generate_time:.5f}s, ttft_time: {ttft_time:.5f}s, wait_scheduled_time: {wait_scheduled_time:.5f}s, time_in_queue: {time_in_queue:.5f}s, last-first time: {last_token_time - first_scheduled_time}\n",
            color="red",
        )

    return generate_time, ttft_time, decode_time, wait_scheduled_time


EMBEDD_DIMS = {
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "text-embedding-ada-002": 1536,
}


class EmbeddingEnv:

    def __init__(
        self, embed_name="BAAI/bge-large-en-v1.5", embed_batch_size=20, device="cuda:0"
    ):
        self.embed_name = embed_name
        self.embed_batch_size = embed_batch_size

        assert embed_name in EMBEDD_DIMS
        self.dim = EMBEDD_DIMS[embed_name]

        if "BAAI" in embed_name:
            print(f"use huggingface embedding {embed_name}")
            self.embed_model = HuggingFaceEmbedding(
                model_name=embed_name, embed_batch_size=embed_batch_size, device=device
            )
        else:
            print(f"use openai embedding {embed_name}")
            self.embed_model = OpenAIEmbedding(
                model=embed_name, embed_batch_size=embed_batch_size
            )

        Settings.embed_model = self.embed_model
        print_text(
            f"EmbeddingEnv: embed_name {embed_name}, embed_batch_size {self.embed_batch_size}, dim {self.dim}\n",
            color="red",
        )

    def __str__(self):
        return f"{self.embed_name} {self.embed_batch_size}"

    def get_embedding(self, query_str):
        embedding = self.embed_model._get_text_embedding(query_str)
        return embedding

    def get_embeddings(self, query_str_list):
        embeddings = self.embed_model._get_text_embeddings(query_str_list)
        return embeddings

    def calculate_similarity(self, query1, query2):
        # Cosine similarity
        embedding1 = self.embed_model.get_embedding(query1)
        embedding2 = self.embed_model.get_embedding(query2)
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        similarity = round(dot_product / (norm1 * norm2), 6)
        return similarity

    # def parallel_generate_embedding(self,
    #                                 entities,
    #                                 step,
    #                                 devices=["cuda:0", "cuda:2"]):
    #     nproc = len(devices)
    #     job_len = len(entities) // nproc
    #     jobs = [
    #         entities[i:i + job_len] for i in range(0, len(entities), job_len)
    #     ]

    #     # multi processing
    #     for i, job in enumerate(range(jobs)):
    #         save_path = './embedding_{i}.json'
    #         process_one_job(job, step, save_path)


class EmbedCache:

    def __init__(
        self, db_name="EmbedCache", embed_name="BAAI/bge-large-en-v1.5", verbose=False
    ):
        from database.milvus import MilvusDB

        self.embed_model = EmbeddingEnv(embed_name=embed_name)
        self.cache = MilvusDB(
            db_name, 1024, overwrite=True, metric="COSINE", verbose=False
        )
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
            print_text(f"reuse_kg_seq_blocks {reuse_kg_seq_blocks}\n", color="red")

        reuse_meta = {}
        for token_hash, token_pos, token_len, blocks in reuse_kg_seq_blocks:
            token_offset = (token_pos, token_len)
            kg_seq = self.id_token_offset_to_kgseq[id][token_offset]
            reuse_meta[kg_seq] = (token_hash, token_offset, blocks)
        self.store_reuse_meta[id] = reuse_meta

    def get_blocks_to_copy_with_offset(self, question, id, kg_seqs):
        embedding = self.similary_question_cache.get_embedding(question)
        ids, distances = self.similary_question_cache.search(embedding, limit=1)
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

        self.debug_overlap_info[id] = (similary_id, similary_distance, overlap_rate)

        if self.verbose:
            print_text(f"current question: {question}\n", color="red")
            print_text(
                f"similarly question: {self.questions[similary_id]}, similarity {similary_distance:.3f}\n",
                color="red",
            )
            print_text(
                f"overlap_kg_seqs: {len(overlap_kg_seqs)}, {overlap_rate:.2%}\n",
                color="red",
            )

        # if overlap_rate >= 0.8:
        if overlap_rate < self.similary_threshold:
            return None

        # new_kg_seqs_order = list(overlap_kg_seqs) + list(diff_kg_seqs)

        # reuse_blocks = []
        curr = 0
        block_copy_info = []
        for kg_seq in overlap_kg_seqs:
            token_hash, token_offset, blocks = self.store_reuse_meta[similary_id][
                kg_seq
            ]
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
                color="red",
            )

        while exceeded_token_num > 0 and len(block_copy_info) > 0:
            start, end, block = block_copy_info.pop()
            # logger.info("pop block %s start %s end %s", block, start, end)
            last_block_num = end - start
            if last_block_num <= exceeded_token_num:
                exceeded_token_num -= last_block_num
            else:
                block_copy_info.append([start, end - exceeded_token_num, block])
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
                (src_block_num, start_block_num, 0, start_offset, write_len)
            )

            if write_len < token_len:
                last_write_len = token_len - write_len
                end_block_num = end // self.block_size
                ###### for check
                end_offset = end % self.block_size
                assert end_block_num != start_block_num
                assert last_write_len == end_offset
                ######
                blocks_to_copy_with_offset.append(
                    (src_block_num, end_block_num, write_len, 0, last_write_len)
                )

        if self.verbose:
            print_text(
                f"reuse: blocks_to_copy_with_offset {blocks_to_copy_with_offset}",
                color="red",
            )
        return blocks_to_copy_with_offset

    def update_info(self, id, kg_seqs, question, kg_seq_token_offset):
        self.kg_seqs[id] = kg_seqs
        self.questions[id] = question

        token_offset_to_kgseq = {}
        for kg_seq, token_offset in zip(kg_seqs, kg_seq_token_offset):
            token_offset_to_kgseq[tuple(token_offset)] = kg_seq
        self.id_token_offset_to_kgseq[id] = token_offset_to_kgseq


class LLMEnv:

    def __init__(
        self,
        llm_model_name="llama2:7b",
        chunk_size=512,
        chunk_overlap=20,
        verbose=False,
    ):

        self.logger: Logger = None
        self.timer: Timer = None

        self.verbose = verbose
        self.llm_model_name = llm_model_name

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

        if "llama" in llm_model_name:
            self.keyword_extract_prompt_template = llama_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = llama_synonym_expand_prompt_template
        elif "gemma" in llm_model_name or "instruct" in llm_model_name:
            self.keyword_extract_prompt_template = gemma_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = gemma_synonym_expand_prompt_template
        # elif 'command' in llm_model_name:
        #     self.keyword_extract_prompt_template = command_keyword_extract_prompt_template
        #     self.synonym_expand_prompt_template = command_synonym_expand_prompt_template
        else:
            self.keyword_extract_prompt_template = llama_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = llama_synonym_expand_prompt_template

        self.QA_system_prompt = llama_QA_system_prompt
        self.QA_prompt_template = llama_QA_prompt_template
        self.QA_graph_prompt_template = llama_QA_graph_prompt_template

    def set_timer(self, timer: Timer):
        self.timer = timer

    def set_logger(self, logger: Logger):
        self.logger = logger

    def get_prompt(self, query, nodes, mode):
        # TODO（sanzo）：embedding simiary match before process graph retrieve

        if len(nodes) == 0:
            context = "No relevant external documentation provided."
            print_text("No relevant external documentation provided.\n", color="red")
            # return Response("Empty Response")
        else:
            text_chunks = [node.get_text() for node in nodes]
            # text_chunks[0] = text_chunks[0] + ', '
            context = "\n\n".join(text_chunks)
        # print(text_chunks)
        # print("len_text_chunks", len(text_chunks))
        # if len(text_chunks) > 0:
        # else:
        #     context = 'No relevant external documentation provided.'
        # print("context", context)

        if mode == "VectorRAG":
            prompt = self.QA_prompt_template.format(query=query, context=context)
        elif mode == "GraphRAG" or mode == "HybridRAG":
            prompt = self.QA_graph_prompt_template.format(context=context, query=query)
        return prompt

    def complete(self, prompt: str, info: str) -> str:
        pass

    def generate(self, query, nodes: List[NodeWithScore], mode):
        prompt = self.get_prompt(query=query, nodes=nodes, mode=mode)
        re
        response = self.complete(prompt=prompt)
        return response

    def generate_same_question(
        self, question="Why did the Lakers take Bronny?", verbose=False
    ):
        prompt = generate_similary_question_prompt_template.format(question=question)
        response = self.complete(prompt).text

        tag_word = "Similar Question:"
        if tag_word in response:
            pos = response.find(tag_word) + len(tag_word)
            parse_question = response[pos:].strip()
        else:
            parse_question = ""

        if verbose:
            print_text(f"{prompt}\n", color="yellow")
            print_text(f"{response}\n", color="green")
            print_text(f"{parse_question!r}\n", color="red")
        return parse_question

    def __str__(self):
        return f"{self.llm_model_name} {self.chunk_size} {self.chunk_overlap}"


class OpenAIEnv(LLMEnv):

    def __init__(
        self,
        llm_model_name="gpt-3.5-turbo",
        llm_embed_name="text-embedding-ada-002",
        chunk_size=512,
        chunk_overlap=20,
        embed_batch_size=500,
        verbose=False,
    ):

        super().__init__()

        os.environ["OPENAI_API_BASE"] = "https://one.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://key.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://cd.aiskt.com/v1"
        os.environ["OPENAI_API_KEY"] = (
            "sk-yPHzp8gYWXwXEykh0684DfA8230f4c519dA8C1784808E5C7"
        )

        Settings.llm = OpenAI(temperature=0, model=llm_model_name)
        Settings.embed_model = OpenAIEmbedding(
            model=llm_embed_name, embed_batch_size=embed_batch_size
        )

        self.token_counter = TokenCountingHandler(
            tokenizer=tiktoken.encoding_for_model("gpt-3.5-turbo").encode,
            verbose=verbose,
        )
        Settings.callback_manager = CallbackManager([self.token_counter])
        self.callback_manager = Settings.callback_manager

        self.llm = Settings.llm
        self.dim = 1536

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

    def clear_token_counter(self):
        self.token_counter.reset_counts()

    def print_token_info(self):
        print_text(
            f"\nEmbedding Tokens: {self.token_counter.total_embedding_token_count}\n"
            f"LLM Prompt Tokens: {self.token_counter.prompt_llm_token_count}\n"
            f"LLM Completion Tokens: {self.token_counter.completion_llm_token_count}\n"
            f"Total LLM Token Count: {self.token_counter.total_llm_token_count}\n",
            color="red",
        )


class OllamaEnv(LLMEnv):

    def __init__(
        self,
        llm_model_name="llama2:7b",
        #  llm_embed_name="BAAI/bge-large-en-v1.5",
        #  embed_batch_size=20,
        chunk_size=512,
        chunk_overlap=20,
        # device='cuda:0',
        timeout=300,
        port=11434,
        QA_graph_prompt_template=None,
        verbose=False,
    ):

        super().__init__(
            llm_model_name=llm_model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            verbose=verbose,
        )

        base_url = f"http://localhost:{port}"
        self.llm = Ollama(
            model=llm_model_name, request_timeout=timeout, base_url=base_url
        )

        Settings.llm = self.llm
        self.chunk_size = Settings.chunk_size
        self.chunk_overlap = Settings.chunk_overlap

        if QA_graph_prompt_template is not None:
            self.QA_graph_prompt_template = QA_graph_prompt_template

        print_text(
            f"llm_model_name: {llm_model_name} chunk_size: {chunk_size}, chunk_overlap: {chunk_overlap}\n",
            color="red",
        )

        response = self.complete("who are you?")
        print_text(
            f"\ntest llm model {self.llm_model_name}:\n {response}\n", color="red"
        )

    def complete(self, prompt, info=""):

        response = self.llm.complete(prompt)

        print_text(f"{prompt}\n", color="yellow")
        print_text(f"{response.text}\n", color="green")

        (
            generate_time,
            load_time,
            prefill_time,
            decode_time,
            prompt_len,
            generate_len,
        ) = self.parse_response_time(response)

        if self.logger is not None:
            self.logger.add(f"{info}generate_time", generate_time)
            self.logger.add(f"{info}load_time", load_time)
            self.logger.add(f"{info}prefill_time", prefill_time)
            self.logger.add(f"{info}decode_time", decode_time)
            self.logger.add(f"{info}prompt_len", prompt_len)
            self.logger.add(f"{info}generate_len", generate_len)

        if self.verbose:
            print_text(
                f"generate_time {generate_time:.3f}s, load_time {load_time:.3f}s, prefill_time {prefill_time:.3f}s, decode_time {decode_time:.3f}s, prompt_len {prompt_len}, generate_len {generate_len}\n",
                color="red",
            )

        return response.text

    def parse_response_time(self, response, verbose=False):
        # total_duration: time spent generating the response
        total_time = response.raw["total_duration"] / 1e9

        # load_duration: time spent in nanoseconds loading the model
        load_time = response.raw["load_duration"] / 1e9

        # (prefill): prompt_eval_duration: time spent in nanoseconds evaluating the prompt
        prefill_time = response.raw["prompt_eval_duration"] / 1e9

        # (generation): eval_duration: time in nanoseconds spent generating the response
        decode_time = response.raw["eval_duration"] / 1e9

        # prompt_eval_count: number of tokens in the prompt
        prompt_len = (
            response.raw["prompt_eval_count"]
            if "prompt_eval_count" in response.raw
            else 0
        )

        # eval_count: number of tokens in the response
        generate_len = response.raw["eval_count"]

        # print(f'total_duration: {total_duration:.3f}ms, load_duration: {load_duration:.3f}ms, prompt_eval_duration: {prompt_eval_duration:.3f}ms, eval_duration: {eval_duration:.3f}ms')
        if verbose:
            print_text(
                f"total_duration: {total_time:.3f}ms, load, prompt, eval: ({load_time:.3f}, {prefill_time:.3f}, {decode_time:.3f})ms\n",
                color="red",
            )
            print_text(
                f"prompt_eval_count: {prompt_len} tokens, eval_count: {generate_len} tokens\n",
                color="red",
            )

            # print(total_duration, prompt_eval_duration + eval_duration + load_time)

        return (
            total_time,
            load_time,
            prefill_time,
            decode_time,
            prompt_len,
            generate_len,
        )


class VllmEnv(LLMEnv):

    def __init__(
        self,
        llm_model_name="llama2:7b",
        chunk_size=512,
        chunk_overlap=20,
        tensor_parallel=1,
        memory_utilization=0.8,
        max_tokens=2048,
        enable_prefix=False,
        enable_reuse=False,
        cuda_visible_devices="",
        logging_level="WARN",
        similary_threshold=0.5,
        verbose=False,
    ):

        self.id = 0
        self.enable_reuse = enable_reuse
        self.enable_prefix = enable_prefix
        if cuda_visible_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        os.environ["VLLM_LOGGING_LEVEL"] = logging_level

        super().__init__(
            llm_model_name=llm_model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            verbose=verbose,
        )

        self.chunk_size = Settings.chunk_size
        self.chunk_overlap = Settings.chunk_overlap

        VLLM_MODEL_PATH = {
            "vllm_llama2:7b": "/home/hdd/model/LLama-2-7b-chat-hf",
            "vllm_llama2:13b": "/home/hdd/model/LLama-2-13b-chat-hf",
            "vllm_llama2:70b": "/home/hdd/model/LLama-2-70b-chat-hf",
            "vllm_yi:34b": "/home/hdd/model/Yi-34B-Chat",
            "vllm_yi:34b_8bit": "/home/hdd/model/Yi-34B-Chat-8bits",
            "vllm_yi-1.5:34b": "/home/hdd/model/Yi-1.5-34B-Chat",
            "vllm_vicuna:33b": "/home/hdd/model/vicuna-33b-v1.3",
        }

        assert (
            llm_model_name in VLLM_MODEL_PATH.keys()
        ), f"llm model {llm_model_name} not support!"

        vllm_model_name = VLLM_MODEL_PATH[llm_model_name]

        # assert llm_embed_name in EMBEDD_DIMS.keys(
        # ), f'embed model {llm_embed_name} not support!'
        # self.dim = EMBEDD_DIMS[llm_embed_name]

        from vllm import LLM, SamplingParams

        self.sampling_params = SamplingParams(
            temperature=0,
            top_p=0.95,
            max_tokens=max_tokens,
        )

        self.llm = LLM(
            model=vllm_model_name,
            tensor_parallel_size=tensor_parallel,
            gpu_memory_utilization=memory_utilization,
            tokenizer_mode="auto",
            enable_prefix_caching=enable_prefix,
            enable_reuse=enable_reuse,
        )
        Settings.llm = self.llm

        # block_manager = llm.llm_engine.scheduler.block_manager
        # block_size = block_manager.block_size

        self.reuse_cache = ReuseCache(
            block_size=16, similary_threshold=similary_threshold, verbose=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(vllm_model_name)

    def run_store_task(self):
        # return self.llm.run_store_task()
        return self.llm.llm_engine.run_store_task()

    def complete(self, prompt=None, reuse_meta=None, info="", prompt_token_ids=None):
        assert not prompt or not prompt_token_ids
        time_generate = -time.time()
        outputs = self.llm.generate(
            prompts=prompt,
            prompt_token_ids=prompt_token_ids,
            sampling_params=self.sampling_params,
            reuse_meta=reuse_meta,
        )
        time_generate += time.time()

        response = outputs[0].outputs[0].text

        print_text(f"{prompt}\n", color="yellow")
        print_text(f"{response}\n", color="green")

        output = outputs[0]  # vllm.outputs.RequestOutput
        metrics = outputs[0].metrics

        prompt_len = len(output.prompt_token_ids)
        generate_len = len(output.outputs[0].token_ids)

        generate_time, prefill_time, decode_time, wait_scheduled_time = (
            parse_vllm_metrics(metrics)
        )

        print_text(
            f"generate {time_generate:.3f} generate {generate_time:.3f} prefill {prefill_time:.3f} decode {decode_time:.3f} wait_scheduled_time {wait_scheduled_time:.3f}\n",
            color="red",
        )
        if self.logger is not None:
            self.logger.add(f"{info}generate_len", generate_len)
            self.logger.add(f"{info}prefill_time", prefill_time)
            self.logger.add(f"{info}decode_time", decode_time)
            self.logger.add(f"{info}wait_scheduled_time", wait_scheduled_time)
            self.logger.add(f"{info}prompt_len", prompt_len)

        return response

    def generate(self, query, nodes: List[NodeWithScore], mode):

        text_chunks = [
            n.node.get_content(metadata_mode=MetadataMode.LLM) for n in nodes
        ]
        kg_seqs_str = text_chunks[0]

        text_chunks[0] = text_chunks[0] + ", "

        context = "\n\n".join(text_chunks)

        if self.enable_reuse is False or mode == "VectorRAG":
            prompt = self.QA_prompt_template.format(query=query, context=context)

            response = self.complete(prompt)

        elif mode == "GraphRAG" or mode == "HybridRAG":
            prompt = self.QA_graph_prompt_template.format(context=context, query=query)

            reuse_seq_token_offset, reuse_seqs = self.get_kg_seq_token_offset(
                prompt=prompt, kg_seqs_str=kg_seqs_str
            )

            self.reuse_cache.update_info(
                self.id, reuse_seqs, query, reuse_seq_token_offset
            )
            blocks_to_copy_with_offset = (
                self.reuse_cache.get_blocks_to_copy_with_offset(
                    query, self.id, reuse_seqs
                )
            )

            reuse_meta = {
                "kg_seq_token_offset": reuse_seq_token_offset,
                "blocks_to_copy_with_offset": blocks_to_copy_with_offset,
            }

            response = self.complete(prompt=prompt, reuse_meta=reuse_meta)

            reuse_kg_seq_blocks = self.run_store_task()
            self.reuse_cache.update_reuse_blocks(self.id, reuse_kg_seq_blocks)

        else:
            raise NotImplementedError(f"{mode} not support!")

        # print_text(f"{prompt}\n", color='yellow')
        # print_text(f"{response}\n", color='green')

        self.id += 1
        return response

    def encode(self, text, special=True):
        return self.tokenizer.encode(text, add_special_tokens=special)

    def decode(self, text):
        return self.tokenizer.decode(text)

    # TODO (sanzo): separate system_prompt_token_offset from kg_seq_token_offset
    def get_kg_seq_token_offset(self, prompt, kg_seqs_str):
        prompt_token = self.encode(prompt)

        # system_prompt = self.QA_graph_system_prompt
        system_prompt = self.QA_system_prompt
        system_prompt_token = self.encode(system_prompt, special=True)
        system_prompt_token_offset = (0, len(system_prompt_token))

        kg_seqs = [seq + "," for seq in kg_seqs_str.split(", ")]

        kg_seqs_token_offset = []
        curr = len(system_prompt_token)

        for kg_seq in kg_seqs:
            kg_seq_token = self.encode(kg_seq, special=False)
            kg_seq_token_len = len(kg_seq_token)

            assert (
                prompt_token[curr : curr + kg_seq_token_len] == kg_seq_token
            ), f"kg_seq_token: {kg_seq_token}\nprompt_token: {prompt_token[curr : curr + kg_seq_token_len]}"

            kg_seqs_token_offset.append((curr, kg_seq_token_len))
            curr += kg_seq_token_len

        reuse_seq_token_offset = [system_prompt_token_offset] + kg_seqs_token_offset

        reuse_seqs = [system_prompt] + kg_seqs

        return reuse_seq_token_offset, reuse_seqs


class HuggingfaceLLM(LLMEnv):

    def __init__(
        self,
        llm_model_name="NousResearch/LLama-2-7b-chat-hf",
        device="cuda:0",
        chunk_size=512,
        chunk_overlap=20,
        verbose=False,
        max_tokens=2048,
    ):
        super().__init__(
            llm_model_name=llm_model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            verbose=verbose,
        )

        self.device = device
        if torch.cuda.is_available() and "cuda" in self.device:
            torch.cuda.set_device(self.device)
        else:
            self.device = "cpu"
            if verbose:
                print_text(
                    f"CUDA not available or not selected, falling back to CPU for model {llm_model_name}\n",
                    color="yellow",
                )

        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name, use_fast=False)

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                if verbose:
                    print_text(
                        f"Tokenizer pad_token_id not set, setting to eos_token_id: {self.tokenizer.eos_token_id}\n",
                        color="blue",
                    )
            else:
                if (
                    hasattr(self.tokenizer, "unk_token_id")
                    and self.tokenizer.unk_token_id is not None
                ):
                    self.tokenizer.pad_token_id = self.tokenizer.unk_token_id
                    if verbose:
                        print_text(
                            f"Tokenizer pad_token_id and eos_token_id not set, setting pad_token_id to unk_token_id: {self.tokenizer.unk_token_id}\n",
                            color="yellow",
                        )
                else:
                    if verbose:
                        print_text(
                            f"Warning: Tokenizer pad_token_id and eos_token_id are not set, and no unk_token_id available. Padding may not work correctly.\n",
                            color="red",
                        )

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                llm_model_name,
                torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
                attn_implementation="sdpa",
            ).to(self.device)
            self.model.eval()
        except Exception as e:
            print_text(
                f"Error loading model {llm_model_name} to device {self.device}: {e}\n",
                color="red",
            )
            raise

        self.max_tokens = max_tokens

        print_text(
            f"HuggingfaceLLM: llm_model_name {llm_model_name}, device {self.device}\n",
            color="red",
        )
        if self.verbose:
            try:
                test_prompt = "Hello"
                print_text(
                    f"Testing model with prompt: '{test_prompt}'\n", color="blue"
                )
                test_response = self.complete(test_prompt, info="initial_load_test")
                print_text(
                    f"HuggingfaceLLM {self.llm_model_name} loaded successfully and initial test completed. Response snippet: {test_response[:50]}...\n",
                    color="green",
                )
            except Exception as e:
                print_text(
                    f"Error during initial test completion for HuggingfaceLLM {self.llm_model_name}: {e}\n",
                    color="red",
                )

    def complete(self, prompt: str, info: str = "") -> str:
        time_generate = -time.time()

        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False, padding=True
        ).to(self.device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        input_length = input_ids.size(-1)

        eos_token_id_to_use = self.tokenizer.eos_token_id
        if eos_token_id_to_use is None and self.verbose:
            print_text(
                "Warning: tokenizer.eos_token_id is None. Generation might not stop correctly.\n",
                color="yellow",
            )

        generation_config = GenerationConfig(
            do_sample=False,
            repetition_penalty=1.0,
            num_beams=1,
            eos_token_id=eos_token_id_to_use,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=self.max_tokens,
        )

        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            use_cache=True,
        )

        time_generate += time.time()

        generated_ids = outputs[0][input_length:]
        generated_text = self.tokenizer.decode(
            generated_ids.tolist(), skip_special_tokens=True
        )

        if self.verbose:
            print_text(f"Prompt:\n{prompt}\n", color="yellow")
            print_text(f"Response:\n{generated_text}\n", color="green")

        prompt_len = input_length
        generate_len = generated_ids.size(-1)

        if self.logger is not None:
            self.logger.add(f"{info}generate_time", time_generate)
            self.logger.add(f"{info}prompt_len", prompt_len)
            self.logger.add(f"{info}generate_len", generate_len)

        if self.verbose:
            print_text(
                f"{info}generate_time {time_generate:.3f}s, prompt_len {prompt_len}, generate_len {generate_len}\n",
                color="red",
            )

        return generated_text


class SGLangEnv(LLMEnv):
    def __init__(
        self,
        llm_model_name="llama2:7b",
        chunk_size=512,
        chunk_overlap=20,
        verbose=False,
        max_tokens=20,
        temperature=0.0,
        port=31000,
        host="127.0.0.1",
        chunked_prefill_size=20000,
        mem_fraction_static=0.9,
        log_level="info",
        gpu_id=2,
        tp=1,
    ):
        super().__init__(
            llm_model_name=llm_model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            verbose=verbose,
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.port = port
        self.host = host
        self.chunked_prefill_size = chunked_prefill_size
        self.mem_fraction_static = mem_fraction_static
        self.log_level = log_level

        server_args_for_engine = RealServerArgs(
            model_path=llm_model_name,
            port=port,
            host=host,
            device="cuda",
            tp_size=tp,
            base_gpu_id=gpu_id,
            chunked_prefill_size=chunked_prefill_size,
            mem_fraction_static=mem_fraction_static,
            log_level=log_level,
            disable_overlap_schedule=True,
        )

        self.model = sgl.Engine(server_args=server_args_for_engine)

        self.tokenizer = None

    def complete(self, prompt: str, info: str = "") -> str:
        sampling_params = {
            "temperature": self.temperature,
            "max_new_tokens": self.max_tokens,
            "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
        }
        outputs = self.model.generate(prompt, sampling_params)
        prompt_tokens = outputs["meta_info"]["prompt_tokens"]
        cached_tokens = outputs["meta_info"]["cached_tokens"]
        cache_hit_rate = cached_tokens / prompt_tokens
        return (
            outputs.get("text", "").strip(),
            prompt_tokens,
            cached_tokens,
            cache_hit_rate,
        )

    def complete_depattn(
        self,
        prompt: str,
        system: str,
        context: list,
        query: str,
        info: str = "",
        model: str = None,
        max_tokens_override: int = None,
    ) -> tuple[str, int, int, float]:
        sampling_params = {
            "temperature": self.temperature,
            "max_new_tokens": (
                self.max_tokens if max_tokens_override is None else max_tokens_override
            ),
            "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
        }
        depcache_info = DepCacheInfo(system=system, context=context, query=query, id=10)
        outputs = self.model.generate(
            prompt=prompt, sampling_params=sampling_params, depcache_info=depcache_info
        )
        prompt_tokens = outputs["meta_info"]["prompt_tokens"]
        cached_tokens = outputs["meta_info"]["cached_tokens"]
        cache_hit_rate = cached_tokens / prompt_tokens
        return (
            outputs.get("text", "").strip(),
            prompt_tokens,
            cached_tokens,
            cache_hit_rate,
        )

    def __str__(self):
        return f"{self.llm_model_name} {self.chunk_size} {self.chunk_overlap}"


class ChatBot:

    def __init__(self, llm_supplier="openai"):

        config_path = f"{home_dir}/rag-cache/utils/{llm_supplier}_config.json"
        assert file_exist(config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        # initial LLM configuration
        self.llm_supplier = llm_supplier
        self.api_key = config["api_key"]
        self.base_url = config["base_url"]
        self.model = config["model"]
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        print(f"{self.model=}")
        print(f"{self.api_key=}")
        print(f"{self.base_url=}")

    def chat(self, context, temperature=0):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": context,
                        # prompt_extract_triplest_str.format(context=context)
                    }
                ],
                temperature=temperature,
                stream=False,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error in LLM API call: {e}")
            return None


def test_ollama_generate_time(llm_env, num):  # enable_prefix_caching=True,
    # enable_reuse=True,
    llm_env.clear_token_counter()
    all_times = []
    for i in range(0, num):
        time_cost = -time.time()
        response = llm_env.complete("who are you? tell me about a love story.")
        time_cost += time.time()
        all_times.append(time_cost)
        print(f"query {i} cost {time_cost:.2f}")
        print(f"response: {response}")
    print("all_times:", all_times)
    print(f"time_cost: {np.average(all_times):.2f}({np.var(all_times):.2f})")
    llm_env.print_token_info()


def test_ollama_response(llm_env):
    response = llm_env.complete(
        """
        Ah, a love story! *smiles* I am LLaMA, an AI assistant developed by Meta AI that can understand and respond to human input in a conversational manner. I'm here to help you with any questions or topics you'd like to discuss, including love stories! 💖

        what the length of this passge?

    """
    )
    print(response)


def test_get_entities():
    question = "tell me about sanzo"
    keywrods = llm_env.extract_keyword(question=question, max_keywords=5)
    synonyms = llm_env.synonym_expand(keywords=keywrods, max_keywords=5)
    print(type(synonyms))

    entities = llm_env.get_entities(query_str=question, max_keywords=5)
    print(entities)


def test_generate_same_question():

    questions = [
        "How much did Avatar: The Way of Water earn in its debut weekend at U.S.?",
        "When was the Final Fantasy Pixel Remaster Series be released on Nintendo Switch?",
        "What movie won the Oscar for Best Animated Film in 2023?",
        "Who discovered asteroid 2022 YG?",
        "Which team won the Peach Bowl 2022?",
        "Which team won the 2023 Desert Hockey Classic?",
        "What is the price of Microsoft 365 Basic per month?",
    ]

    for question in questions:
        same_quesion = llm_env.generate_same_question(question=question, verbose=True)
        print("same_question: ", same_quesion)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--llm",
        # choices=[
        #     'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
        #     'vicuna:7b', 'vicuna:13b'
        # ],
        default="llama3:8b",
        type=str,
        help="llm, e.g. (llama2:7b, llama2:13b...)",
        required=True,
    )

    parser.add_argument(
        "--port",
        default=11434,
        type=int,
        help="ollama serve port",
    )

    parser.add_argument("--enable_reuse", action="store_true", help="")

    parser.add_argument("--enable_prefix", action="store_true", help="")

    args = parser.parse_args()
    print("args:", args)

    if args.llm == "chatgpt":
        llm_env = OpenAIEnv()
    elif "vllm_" in args.llm:
        llm_env = VllmEnv(
            llm_model_name=args.llm,
            max_tokens=10,
            tensor_parallel=1,
            enable_reuse=args.enable_reuse,
            enable_prefix=args.enable_prefix,
            memory_utilization=0.8,
            cuda_visible_devices="0",
        )
    else:
        llm_env = OllamaEnv(llm_model_name=args.llm, port=args.port, verbose=True)

    def test_vllm_env(llm_env: LLMEnv):
        response = llm_env.complete("what mean of'hello world' in chinese?")
        print("response:", response)

    # test_ollama_generate_time(llm_env, 3)
    # test_get_entities()
    # test_ollama_response(llm_env)
    # test_vllm_env(llm_env)

    llm = ChatBot(llm_supplier="openai")
    response = llm.chat("hello, who are you?")
    print(f"{response=}")

    llm = ChatBot(llm_supplier="deepseek")
    response = llm.chat("hello, who are you?")
    print(f"{response=}")
