from typing import Callable, List, Optional

import tiktoken

# from transformers import AutoTokenizer


# def truncation(model, preamble, context, query, reserve=20):

#     if "llama" in model.lower():
#         model = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
#     elif "mistral" in model.lower():
#         model = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
#     else:
#         raise ValueError(f"Unknown model: {model}")

#     config = AutoConfig.from_pretrained(pretrained_model_name_or_path=model)

#     tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model)

#     all_token_num = len(tokenizer.encode(preamble + context + query))

#     max_tokens = config.max_position_embeddings

#     print(f"{model}, max_tokens {max_tokens}")

#     if all_token_num + reserve < max_tokens:
#         # print("enought buget!")
#         return context

#     context_tokens = tokenizer.encode(context)

#     truncated_num = all_token_num + reserve - max_tokens

#     print("has truncated_num", truncated_num)

#     context = tokenizer.decode(context_tokens[:-truncated_num])

#     return context


def create_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 0,
):

    if chunk_size == -1:
        return [text]

    encoding = tiktoken.get_encoding("cl100k_base")

    ids = encoding.encode(text)

    print(f"{text=}\n{ids=}")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        chunk_overlap = 0  # 简单兜底

    step = chunk_size - chunk_overlap if chunk_size > chunk_overlap else chunk_size

    chunks: List[str] = []
    i = 0
    n = len(ids)
    while i < n:
        j = min(i + chunk_size, n)
        piece_ids = ids[i:j]
        chunk = encoding.decode(piece_ids)
        chunks.append(chunk)
        i += step

    return chunks
