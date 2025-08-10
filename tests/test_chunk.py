import math

import tiktoken

from utils.chunk import create_chunks


def token_len(s: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(s))


def test_empty_text():
    assert create_chunks("", chunk_size=10) == []


def test_no_overlap_basic():
    text = "Hello world! " * 100  # 重复生成长文本
    chunks = create_chunks(text, chunk_size=50, chunk_overlap=0)
    # 每个chunk的token数不应超过50
    assert all(token_len(c) <= 50 for c in chunks)
    # 连接后应与原文等价（解码再编码的可逆性下）
    assert "".join(chunks) == text


def test_with_overlap():
    text = "This is a sentence. " * 80
    chunk_size = 40
    overlap = 10
    chunks = create_chunks(text, chunk_size=chunk_size, chunk_overlap=overlap)
    # 每个chunk不超过 chunk_size
    assert all(token_len(c) <= chunk_size for c in chunks)
    # 相邻两块应有重叠（用token对比更稳妥）
    enc = tiktoken.get_encoding("cl100k_base")
    for i in range(len(chunks) - 1):
        tail = enc.encode(chunks[i])[-overlap:]
        head = enc.encode(chunks[i + 1])[:overlap]
        assert tail == head or len(enc.encode(chunks[i])) < overlap  # 首块过短除外


def test_unicode_and_emoji():
    text = "中文测试，有标点。🙂🙂🙂 继续测试！" * 20
    chunks = create_chunks(text, chunk_size=60, chunk_overlap=5)
    assert all(token_len(c) <= 60 for c in chunks)
    # 不要求拼接完全等于原文（因为有overlap），但至少第一块是原文前缀
    assert text.startswith(chunks[0])


def test_small_text_smaller_than_chunk():
    text = "short text"
    chunks = create_chunks(text, chunk_size=100)
    assert chunks == [text]


def test_overlap_safety():
    text = "abc " * 100
    # 非法 overlap 值会被重置
    chunks = create_chunks(text, chunk_size=20, chunk_overlap=1000)
    assert all(token_len(c) <= 20 for c in chunks)
