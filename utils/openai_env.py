import os
import tiktoken
from llama_index.llms.openai import OpenAI
from llama_index.core.utils import print_text
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
# from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import (
    ServiceContext,
    Settings,
)


class OpenAIEnv:

    def __init__(self,
                 llm_mode_name="gpt-3.5-turbo",
                 chunk_size=512,
                 chunk_overlap=20,
                 verbose=False):
        os.environ["OPENAI_API_BASE"] = "https://one.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://key.aiskt.com/v1"
        # os.environ["OPENAI_API_BASE"] = "https://cd.aiskt.com/v1"
        os.environ[
            "OPENAI_API_KEY"] = "sk-yPHzp8gYWXwXEykh0684DfA8230f4c519dA8C1784808E5C7"

        self.token_counter = TokenCountingHandler(
            tokenizer=tiktoken.encoding_for_model(llm_mode_name).encode,
            verbose=verbose,
        )

        self.llm_mode_name = llm_mode_name
        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap
        Settings.llm = OpenAI(temperature=0, model=self.llm_mode_name)
        Settings.callback_manager = CallbackManager([self.token_counter])

        # self.chunk_size = chunk_size
        # self.chunk_overlap = chunk_overlap

        self.llm = Settings.llm
        self.callback_manager = Settings.callback_manager

        # Settings.embed_model = OpenAIEmbedding(
        #     model="text-embedding-3-small", embed_batch_size=100
        # )

        self.service_context = ServiceContext.from_defaults(
            llm=self.llm,
            chunk_size=chunk_size,
            callback_manager=self.callback_manager)

        self.dim = 1536

    # def info(self):
    #     print(f'llm mode {self.llm_mode_name}, chunk_size: {self.chunk_size}, chunk_overlap: {self.chunk_overlap}')

    def clear_token_counter(self):
        self.token_counter.reset_counts()

    def print_token_info(self):
        print_text(
            f"\nEmbedding Tokens: {self.token_counter.total_embedding_token_count}\n"
            f"LLM Prompt Tokens: {self.token_counter.prompt_llm_token_count}\n"
            f"LLM Completion Tokens: {self.token_counter.completion_llm_token_count}\n"
            f"Total LLM Token Count: {self.token_counter.total_llm_token_count}\n",
            color='red')


if __name__ == '__main__':

    from utils.openai_env import OpenAIEnv
    openai_env = OpenAIEnv()
    openai_env.clear_token_counter()
    response = openai_env.llm.complete("hello")
    print(response)
    openai_env.print_token_info()
    openai_env.clear_token_counter()
    openai_env.print_token_info()
