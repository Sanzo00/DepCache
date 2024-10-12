# import argparse
# import datetime
# from utils.rag import RAG, GraphRAG, VectorRAG, HybridRAG
from utils.logger import Logger
# from data.rgb_info import (get_rgb_questions_answer, checkanswer)
# from data.multihop_info import (get_multihop_questions_answer,
#                                 multihop_checkanswer)
from utils.llm_env import (
    # OllamaEnv, EmbeddingEnv,
    VllmEnv)
# from utils.rag_env import GraphLLMEnv, VectorLLMEnv
# from database.milvus import MilvusDB
# from database.nebulagraph import NebulaDB
from transformers import AutoTokenizer


def encode(text, tokenizer, add_special_tokens=True):
    encode_text = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return encode_text


prompt = """
Large Language Models (LLMs) are advanced AI systems trained on vast datasets to process and generate human-like text. These models rely on deep learning architectures, specifically transformers, to handle tasks such as translation, summarization, question answering, and creative writing. LLMs work by predicting the most likely next word in a sequence, using vast amounts of contextual information from their training data. The larger the model and its training data, the more accurate and coherent the generated text can be.

Some of the most popular LLMs include OpenAI’s GPT (Generative Pre-trained Transformer), Google’s BERT (Bidirectional Encoder Representations from Transformers), and Meta’s LLaMA (Large Language Model Meta AI). These models vary in size and structure but share common principles, such as the transformer architecture, which relies on the self-attention mechanism. This mechanism enables LLMs to understand the relationships between words in a sentence, capturing nuances of meaning, context, and syntactic dependencies.

A critical aspect of LLMs is their training, which involves pre-training and fine-tuning. During pre-training, the model is exposed to enormous text corpora to learn the statistical relationships between words and phrases. Fine-tuning then tailors the model to specific tasks or domains, allowing it to become more adept at particular types of text generation or analysis. The result is a model that can understand and generate text in a manner remarkably similar to human language processing.

Despite their impressive capabilities, LLMs face several challenges, including managing bias, mitigating hallucinations (where the model generates inaccurate or misleading information), and handling ambiguity in language. Moreover, scaling these models requires substantial computational resources, leading to discussions about efficiency, accessibility, and environmental impact due to energy consumption.

In practical applications, LLMs have proven useful across various domains. For instance, they are employed in virtual assistants, content generation tools, search engines, and more. Additionally, they are used in scientific research for tasks like literature review automation and even hypothesis generation. In educational contexts, LLMs assist with tutoring, language learning, and personalized content recommendations.

However, the power of LLMs also brings concerns about ethical use. The risk of misinformation, privacy breaches, and malicious use (e.g., generating deceptive content) highlights the need for responsible deployment and governance of LLMs. Researchers are continually exploring ways to improve the interpretability and safety of these models, ensuring they align with societal norms and legal frameworks.

Furthermore, tokenization plays a critical role in how LLMs process text. Tokenization breaks down the input into units, or tokens, that the model can handle. LLMs typically rely on subword tokenization strategies, which help manage rare words and allow the model to understand word parts that carry meaning. This approach enhances the flexibility and precision of the model when encountering complex or previously unseen words.

LLMs are evolving rapidly, with each new generation introducing larger architectures, better training methods, and more efficient inference techniques. The research landscape is vibrant, with new models and innovations emerging regularly. Despite the technical complexities, the core objective remains to improve how machines understand, generate, and interact with human language.

LLaMA (Large Language Model Meta AI) is an open-source large language model developed by Meta. Unlike proprietary models like GPT, LLaMA aims to make state-of-the-art LLM research more accessible to the broader AI community by releasing both model weights and code. LLaMA is designed for various natural language processing tasks and offers multiple sizes, allowing researchers and developers to fine-tune the models for their specific needs. Its open-source nature encourages transparency, reproducibility, and innovation in the AI field.

Gemini is a large language model developed by Google DeepMind. It aims to combine the strengths of two leading AI architectures: LLMs (like GPT) and reinforcement learning, with a focus on real-world decision-making and interaction. The model’s development involves using massive amounts of data to enable the model to handle complex tasks like text generation, analysis, and reasoning. It is designed to enhance AI applications across various domains, including dialogue systems, search, and content creation, and is positioned as a competitor to models like GPT-4.

"""

# question = '\nPlease help me summarize the above.'
# question = '\nTell me what LLM is?'

question = """
question: What is the primary goal of Gemini, the large language model developed by Google DeepMind?

A) To serve as a proprietary competitor to LLaMA
B) To combine LLM capabilities with reinforcement learning for complex real-world decision-making
C) To replace Google’s search engine with AI-driven results
D) To focus solely on creative content generation

Answer the question directly by selecting one of the options (A, B, C, or D). Provide only the letter of your choice, without any additional explanations.

Answer:
"""

if __name__ == '__main__':

    prompt *= 4
    max_tokens = 3

    # llm_model_name = 'vllm_llama2:13b'
    # model_path = '/home/hdd/model/LLama-2-13b-chat-hf'
    # tensor_parallel = 1

    llm_model_name = 'vllm_llama2:70b'
    model_path = '/home/hdd/model/LLama-2-70b-chat-hf'
    tensor_parallel = 4

    llama_tokenizer = AutoTokenizer.from_pretrained(model_path)

    # yi_tokenizer = AutoTokenizer.from_pretrained(
    #     '/home/hdd/model/Yi-34B-Chat-8bits')

    prompt_tokens = encode(prompt, llama_tokenizer, add_special_tokens=True)
    question_tokens = encode(question,
                             llama_tokenizer,
                             add_special_tokens=False)

    print(f'prompt has {len(prompt)} words.')
    print(f'prompt has {len(prompt_tokens)} tokens.')
    print(f'question has {len(question_tokens)} tokens.')

    # token_len = [126, 254, 510, 1020, 2042, 4090]
    # TODO(sanzo): 4096 => llm model parameter
    # token_lens = list(range(4096 - max_tokens - 5, 5, -100))
    import numpy as np
    token_lens = np.linspace(5, 4096 - max_tokens - 5, 200, dtype=int)

    print(token_lens)

    generate_llm = VllmEnv(llm_model_name=llm_model_name,
                           tensor_parallel=tensor_parallel,
                           memory_utilization=0.9,
                           max_tokens=max_tokens)

    # warn-up
    for i in range(3):
        generate_llm.complete('hello_world')

    from utils.base import get_date_now
    logger = Logger(
        log_dir='./log',
        log_name=f'{llm_model_name}-out{max_tokens}-{get_date_now()}.txt')
    generate_llm.set_logger(logger)

    # prompt_tokens = yi_prompt_tokens if 'yi' in llm_model_name else llama_prompt_tokens

    for token_len in token_lens:
        prompt_len = max(token_len - len(question_tokens), 0)
        tokens = prompt_tokens[:prompt_len] + question_tokens
        tokens = tokens[-token_len:]
        assert len(tokens) == token_len
        print(f'intput tokens {len(tokens)}')

        response = generate_llm.complete(prompt_token_ids=tokens)
        logger.add('response', response)
        logger.add('tokens', len(tokens))
        # print('response', response)
    logger.save()
    logger.save(log_name=f'./log/{llm_model_name}.txt')
