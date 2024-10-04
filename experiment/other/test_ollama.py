import time
from ollama._client import Client, AsyncClient

from llama_index.core.utils import print_text


def small_llm(client: Client, model_name, prompt):
    start_time = time.time()
    ret = client.generate(model=model_name, prompt=prompt)
    end_time = time.time()

    print_text(prompt + '\n', color='yellow')
    print_text(ret['response'] + '\n', color='green')
    print_text(f'time_cost {end_time - start_time : .3f}\n', color='red')

    return ret['response'], end_time - start_time


import numpy as np


def test_multi_call(client,
                    round=10,
                    model_name='llama2:7b',
                    prompt="Tell me a joke."):
    all_time_list = []
    for i in range(round):
        ret, time_cost = small_llm(client, model_name, prompt)
        all_time_list.append(time_cost)

    average_time = np.mean(all_time_list)
    print(f'Average time for {model_name} is {average_time:.3f}')


def test_keywrod_prompt(client, model_name, question, max_keywords=5):
    # keyword_prompt = (
    #         f"A question is provided below. Given the question, extract up to {max_keywords} "
    #         "keywords from the text. Focus on extracting the keywords that we can use "
    #         "to best lookup answers to the question. Avoid stopwords.\n"
    #         "Note, only response the results, and result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
    #         # "------------\n"
    #         # "Example:\n"
    #         # "question: Please compare Jordan and James\n"
    #         # "KEYWORDS: Jordan, James, compare\n"
    #         # "------------\n"
    #         f"question: {question}\n")

    keyword_prompt = (
        f"You are an expert in English writing. A question is provided below. Given the question, extract up to {max_keywords} "
        "keywords from the text. Focus on extracting the keywords that we can use "
        "to best lookup answers to the question. Avoid stopwords.\n"
        "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>. only response the results, do not say any word or explain.\n"

        # "Only response the results, do not say any word or explain.\n"
        # "---------------------\n"
        # f"{question}\n"
        # "---------------------\n"
        "------------\n"
        # "Example:\n"
        # "question: What is the new venture launched by Tiger Woods and Rory McIlroy?\n"
        # "KEYWORDS: new venture, Tiger Woods, Rory McIlroy\n"
        f"question: {question}\n"
        "------------\n"
        # "KEYWORDS: "
    )

    ret = small_llm(client, model_name, keyword_prompt)


def test_synonmys_prompt(client, model_name, keyword, max_synonyms=5):
    # synonym_prompt = (
    #     f"A keyword is provided below. Generate up to {max_synonyms} synonyms for the keyword, "
    #     "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    #     "Note, the result following comma-separated format: 'SYNONYMS: <synonyms>\n"
    #     "------------\n"
    #     "Example:\n"
    #     "keyword: Lebron James\n"
    #     "SYNONYMS: LeBron James, King James, LBJ, The Chosen One, The Akron Hammer\n"
    #     "------------\n"
    #     f"keyword: {keyword}\n")

    synonym_prompt = (
        # "Generate synonyms or possible form of keywords up to {max_synonyms} in total,"
        f"You are an expert in English writing. some keywords are provided below. Given the keywrods, Generate synonyms or possible form of keywords up to {max_synonyms}, "
        "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
        # "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
        # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
        # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
        # "Only response the results, do not say any word or explain.\n"
        # "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
        "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>'. only response the results, do not say any word or explain.\n"
        "---------------------\n"
        f"keywords: {keyword}\n"
        "---------------------\n"
        # "SYNONYMS: "
    )

    ret = small_llm(client, model_name, synonym_prompt)


def test_prompt():

    # KEYWORDS: Rory McIlroy, new venture, Tiger Woods, venture, Rory, new, McIlroy, Woods, Tiger
    # synonmys: ['Rory mcilroy', 'New venture', 'Tiger woods', 'Venture', 'Rory', 'New', 'Mcilroy', 'Woods', 'Tiger']

    # KEYWORDS: Release Date, PlayStation, Release, PlayStation VR2, Headset, Sony, Date, VR2
    # SYNONYMS: Release Day, PS, Launch, PSVR2, HMD, Sony Corp., Launch Date, Virtual Reality Headset 2

    client = Client(host='http://localhost:11434')

    question = [
        'Who is Taylor swift?', 'tell me about James',
        'What is the new venture launched by Tiger Woods and Rory McIlroy?',
        "When is the release date for Sony's PlayStation VR2 headset?"
    ]

    for q in question:
        test_keywrod_prompt(client, 'vicuna:33b', q, 5)

    question = [
        'Taylor Swift, singer, songwriter, musician, celebrity', 'James',
        'Tiger Woods, Rory McIlroy, new venture, golf, collaboration',
        'Release date, Sony, PlayStation VR2, headset'
    ]

    for q in question:
        test_synonmys_prompt(client, 'vicuna:33b', q, 5)


if __name__ == '__main__':

    model_name = 'llama2:7b'
    model_name = 'gemma:2b'

    model_name = 'llama2:13b'
    prompt = "who are you?"

    # host = 'http://localhost:11436'
    # client = Client(host=host)
    # test_multi_call(client, round=50, model_name='gemma:2b', prompt="who are you?")
    # test_multi_call(client, round=50, model_name='llama2:7b', prompt="who are you?")
    # test_multi_call(round=10, model_name='gemma:2b', prompt="what is your name?")
    # test_multi_call(round=10, model_name='llama2:13b', prompt="where are you from?")

    test_prompt()
