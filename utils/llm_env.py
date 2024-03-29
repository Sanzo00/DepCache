import os
import tiktoken
from llama_index.llms.openai import OpenAI
from llama_index.core.utils import print_text
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import (
    ServiceContext,
    Settings,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

import time
import argparse
import numpy as np


class LLMEnv:

    def __init__(self, chunk_size=512, chunk_overlap=20, verbose=False):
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

    # def init_env(self,
    #             #  llm_mode_name, llm_embed_name,
    #              chunk_size, chunk_overlap,
    #              embed_dim=1536, embed_batch_size=500):
    # Settings.llm = OpenAI(temperature=0, model=llm_mode_name)
    # Settings.embed_model = OpenAIEmbedding(
    #     model=llm_embed_name, embed_batch_size=embed_batch_size
    # )

    # self.llm = Settings.llm
    # self.dim = embed_dim

    # Settings.chunk_size = chunk_size
    # Settings.chunk_overlap = chunk_overlap

    # self.service_context = ServiceContext.from_defaults(
    #     llm=self.llm,
    #     chunk_size=chunk_size,
    #     chunk_overlap=chunk_overlap,
    #     callback_manager=self.callback_manager)

    def upadte_chunk_size(self, chunk_size):
        self.chunk_size = chunk_size

    def upadte_chunk_overlap(self, chunk_overlap):
        self.chunk_overlap = chunk_overlap

    def complete(self, prompt: str):
        response = self.llm.complete(prompt)
        return response

    def clear_token_counter(self):
        self.token_counter.reset_counts()

    def print_token_info(self):
        print_text(
            f"\nEmbedding Tokens: {self.token_counter.total_embedding_token_count}\n"
            f"LLM Prompt Tokens: {self.token_counter.prompt_llm_token_count}\n"
            f"LLM Completion Tokens: {self.token_counter.completion_llm_token_count}\n"
            f"Total LLM Token Count: {self.token_counter.total_llm_token_count}\n",
            color='red')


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

        self.service_context = ServiceContext.from_defaults(
            llm=self.llm,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            callback_manager=self.callback_manager)

    # def info(self):
    #     print(f'llm mode {self.llm_mode_name}, chunk_size: {self.chunk_size}, chunk_overlap: {self.chunk_overlap}')


EMBEDD_DIMS = {
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "text-embedding-ada-002": 1536,
}


class EmbeddingEnv:

    def __init__(self,
                 embed_name="BAAI/bge-large-en-v1.5",
                 embed_batch_size=500):
        self.embed_name = embed_name
        self.embed_batch_size = embed_batch_size
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=embed_name, embed_batch_size=embed_batch_size)


class OllamaEnv(LLMEnv):

    def __init__(self,
                 llm_mode_name="llama2:7b",
                 llm_embed_name="BAAI/bge-large-en-v1.5",
                 chunk_size=512,
                 chunk_overlap=20,
                 embed_batch_size=20,
                 device='cuda:0',
                 timeout=30,
                 verbose=False):

        super().__init__()

        Settings.llm = Ollama(model=llm_mode_name, request_timeout=timeout)

        if 'BAAI' in llm_embed_name:
            print(f"use huggingface embedding {llm_embed_name}")
            Settings.embed_model = HuggingFaceEmbedding(
                model_name=llm_embed_name,
                embed_batch_size=embed_batch_size,
                device=device)
        else:
            print(f"use openai embedding {llm_embed_name}")
            Settings.embed_model = OpenAIEmbedding(
                model=llm_embed_name, embed_batch_size=embed_batch_size)

        if llm_embed_name not in EMBEDD_DIMS.keys():
            raise NotImplementedError('embed model not support!')

        self.llm = Settings.llm
        self.dim = EMBEDD_DIMS[llm_embed_name]

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

        self.service_context = ServiceContext.from_defaults(
            llm=self.llm,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            callback_manager=self.callback_manager)

        response = self.complete('who are you?')
        print_text(f"test llm model:\n {response}\n", color='red')


# import torch
# from llama_index.llms.huggingface import HuggingFaceLLM
# from llama_index.core import PromptTemplate

# Model names (make sure you have access on HF)
# LLAMA2_7B = "meta-llama/Llama-2-7b-hf"
# LLAMA2_7B_CHAT = "meta-llama/Llama-2-7b-chat-hf"
# LLAMA2_13B = "meta-llama/Llama-2-13b-hf"
# LLAMA2_13B_CHAT = "meta-llama/Llama-2-13b-chat-hf"
# LLAMA2_70B = "meta-llama/Llama-2-70b-hf"
# LLAMA2_70B_CHAT = "meta-llama/Llama-2-70b-chat-hf"

# class HuggingFaceLLMEnv():

#     def __init__(self):

#         super().__init__()

#         selected_model = LLAMA2_13B_CHAT

#         SYSTEM_PROMPT = """You are an AI assistant that answers questions in a friendly manner, based on the given source documents. Here are some rules you always follow:
#         - Generate human readable output, avoid creating output with gibberish text.
#         - Generate only the requested output, don't include any other language before or after the requested output.
#         - Never say thank you, that you are happy to help, that you are an AI agent, etc. Just answer directly.
#         - Generate professional language typically used in business documents in North America.
#         - Never generate offensive or foul language.
#         """

#         query_wrapper_prompt = PromptTemplate(
#             "[INST]<<SYS>>\n" + SYSTEM_PROMPT + "<</SYS>>\n\n{query_str}[/INST] "
#         )

#         llm = HuggingFaceLLM(
#             context_window=4096,
#             max_new_tokens=2048,
#             generate_kwargs={"temperature": 0.0, "do_sample": False},
#             query_wrapper_prompt=query_wrapper_prompt,
#             tokenizer_name=selected_model,
#             model_name=selected_model,
#             device_map="auto",
#             # change these settings below depending on your GPU
#             model_kwargs={"torch_dtype": torch.float16, "load_in_8bit": True},
#         )

#         Settings.llm = Ollama(model=llm_mode_name, request_timeout=30.0)
#         Settings.embed_model = HuggingFaceEmbedding(model_name=llm_embed_name, embed_batch_size=embed_batch_size)

#         if llm_embed_name not in EMBEDD_DIMS.keys():
#             raise NotImplementedError('embed model not support!')

#         self.llm = Settings.llm
#         self.dim = EMBEDD_DIMS[llm_embed_name]

#         Settings.chunk_size = chunk_size
#         Settings.chunk_overlap = chunk_overlap

#         self.service_context = ServiceContext.from_defaults(
#             llm=self.llm,
#             chunk_size=chunk_size,
#             chunk_overlap=chunk_overlap,
#             callback_manager=self.callback_manager)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--num', type=int, default=10)

    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b'
                        ],
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    args = parser.parse_args()
    print('args:', args)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm)
    # llm_env = OllamaEnv(llm_mode_name='llama2:13b')
    # llm_env = OllamaEnv(llm_mode_name='vicuna')
    # llm_env = OllamaEnv(llm_mode_name='vicuna:13b')

    # llm_env = OllamaEnv(llm_mode_name=args.model)
    # llm_env = OllamaEnv(llm_mode_name='gemma')
    # llm_env = OllamaEnv(llm_mode_name='mixtral:7b')

    llm_env.clear_token_counter()
    all_times = []
    for i in range(0, args.num):
        time_cost = -time.time()
        response = llm_env.complete("who are you? tell me about a love story.")
        time_cost += time.time()
        print(f'query {i} cost {time_cost:.2f}')
        all_times.append(time_cost)
        # print(response)
    print(f'time_cost: {np.average(all_times):.2f}({np.var(all_times):.2f})')
    llm_env.print_token_info()

    # llmenv = LLMEnv()
