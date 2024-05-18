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

from utils.prompt import (
    command_keyword_extract_prompt_template,
    command_synonym_expand_prompt_template,
    gemma_keyword_extract_prompt_template,
    gemma_synonym_expand_prompt_template,
)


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
                 port=11434,
                 verbose=False):

        super().__init__()

        base_url = f"http://localhost:{port}"
        Settings.llm = Ollama(model=llm_mode_name,
                              request_timeout=timeout,
                              base_url=base_url)

        if 'llama' in llm_mode_name:
            self.keyword_extract_prompt_template = command_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = command_synonym_expand_prompt_template
        elif 'gemma' in llm_mode_name and 'instruct' in llm_mode_name:
            self.keyword_extract_prompt_template = gemma_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = gemma_synonym_expand_prompt_template
        elif 'command' in llm_mode_name:
            self.keyword_extract_prompt_template = command_keyword_extract_prompt_template
            self.synonym_expand_prompt_template = command_synonym_expand_prompt_template
        else:
            self.keyword_extract_prompt_template = None
            self.synonym_expand_prompt_template = None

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
        self.embed_model = Settings.embed_model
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


def test_ollama_generate_time(llm_env, num):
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

As for a love story, I have many to share, but one that comes to mind is a classic tale of star-crossed lovers. Once upon a time, there was a young man named Jack who lived in a small village nestled in the rolling hills of the countryside. He had grown up with a deep love for music and poetry, spending most of his days playing his guitar and writing verse.

One day, while out on a walk, Jack stumbled upon a beautiful young woman named Rose tending to her family's garden. She was tall and slender, with skin as fair as the moon and hair as bright as the sun. They exchanged greetings, and Jack found himself captivated by her smile. From that moment on, he couldn't shake off the feeling that he had found his soulmate.

However, their love was not meant to be easy. Rose came from a family of strict socialites who disapproved of Jack's unconventional lifestyle and artistic pursuits. They saw him as unsuitable for their daughter, and did everything in their power to keep them apart.

Despite the obstacles, Jack and Rose found ways to be together whenever they could. They would steal away to the garden at dawn, lying on the dew-kissed grass and watching the sunrise together. They would talk of their dreams and aspirations, and find solace in each other's company.

As time passed, Jack realized that he had fallen deeply in love with Rose, but he knew that their love was doomed from the start. He tried to convince her to run away with him, but she refused, fearing the consequences of defying her family's wishes.

In the end, they were torn apart by circumstances beyond their control. Jack left the village, heartbroken and alone, while Rose remained behind, trapped in a life that was not hers. The memory of their love stayed with them both, a bittersweet reminder of what could never be again. 💔

What do you think of this love story? Do you have any other questions or topics you'd like to discuss? ❤️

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
        f'prompt_eval_count: {prompt_eval_count}tokens, eval_count: {eval_count}tokens'
    )
    time_end = time.time()

    print(f'time: {time_end - time_start: .3f}')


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

    args = parser.parse_args()
    print('args:', args)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm, port=args.port)

    test_ollama_generate_time(llm_env, 3)

    # test_ollama_response(llm_env)
