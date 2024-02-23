import os

os.environ["OPENAI_API_KEY"] = "sk-CHylZ7wDdYXPNQnbCdD7EeD38c9a4916Ba18F0559f23D634"
os.environ["OPENAI_API_BASE"] = "https://one.aiskt.com/v1"

from llama_index.core import (
  ServiceContext,
)

from llama_index.llms.openai import OpenAI

chunk_size = 1024
chunk_overlap = 20
llm = OpenAI(temperature=0, model="gpt-3.5-turbo")
service_context = ServiceContext.from_defaults(llm=llm, chunk_size=chunk_size, chunk_overlap=chunk_overlap)