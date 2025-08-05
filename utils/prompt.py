# from utils.llm_env import OllamaEnv
import json

from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType

# from litellm import completion
from utils.base import extract_json_str, print_text

# import re
from utils.timer import Timer

llama_preamble = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
llama_query = "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"


preamble_ms = "You are a helpful assistant responding to questions about data in the tables provided.\n---Goal---:\nAnswer directly without explanation and keep the response short and direct.\nIf you don't know the answer, just say so. Do not make anything up.\n---Data tables---:\n\n"


query_ms = "Please write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}"


llama_preamble_ms = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant responding to questions about data in the tables provided.\n---Goal---:\nAnswer directly without explanation and keep the response short and direct.\nIf you don't know the answer, just say so. Do not make anything up.\n---Data tables---:\n\n"


llama_query_ms = "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"


# MsGraphRAG_prompt_templet_system = (
#         "You are a helpful assistant responding to questions about data in the tables provided.\n"
#         "---Goal---:\n"
#         "Answer directly without explanation and keep the response short and direct.\n"
#         "If you don't know the answer, just say so. Do not make anything up.\n"
#         "---Data tables---:\n"
#         "{context_data}\n"
#     )


# llama_query = "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation.\nQuestion: {question}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"
# llama_query = "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation. If the provided context information is insufficient to answer the question, respond with 'Insufficient Information.'\nQuestion: {question}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"

mistral_preamble = "<s>[INST] You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
mistral_query = "\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}\nAnswer: [/INST]"
# mistral_query = "\n\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation.'\nQuestion: {question}\nAnswer: [/INST]"
# mistral_query = "\n\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation. If the provided context information is insufficient to answer the question, respond with 'Insufficient Information.'\nQuestion: {question}\nAnswer: [/INST]"


mistral_preamble_ms = "<s>[INST] You are a helpful assistant responding to questions about data in the tables provided.\n---Goal---:\nAnswer directly without explanation and keep the response short and direct.\nIf you don't know the answer, just say so. Do not make anything up.\n---Data tables---:\n\n"
mistral_query_ms = "\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}\nAnswer: [/INST]"

qwen_preamble = "<|im_start|>system\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
qwen_query = "<|im_end|>\n<|im_start|>user\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"
# qwen_query = "<|im_end|>\n<|im_start|>user\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation.'\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"
# qwen_query = "<|im_end|>\n<|im_start|>user\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation. If the provided context information is insufficient to answer the question, respond with 'Insufficient Information.'\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"

gpt_preamble = "You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\n"
gpt_query = "\nPlease answer the given question using only the provided context. Respond with the exact answer only, without any additional text or explanation. If the provided context information is insufficient to answer the question, respond with 'Insufficient Information.'\nQuestion: {question}\n"

# gpt_query = "\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation and keep the response short and direct.\nQuestion: {question}\n"

llama_query_norag = "<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"
qwen_query_norag = "<|im_start|>user\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|im_end|>\n<|im_start|>assistant\n"


# llama_summarize_prompt = (
#     "A passage is provided below along with a user query. Summarize the passage concisely, capturing the main points "
#     "and essential details relevant to the query while avoiding unnecessary information. Ensure the summary is "
#     "clear and coherent.\n"
#     "Note, the result should be a single paragraph and should start with SUMMARY:\n"
#     "---------------------\n"
#     "query: {query}\n"
#     "---------------------\n"
#     "chunk_text:{chunk_text}"
#     # "SUMMARY: "
# )
# llama_summarize_prompt_template = PromptTemplate(
#     llama_summarize_prompt,
#     prompt_type=PromptType.SUMMARY,
# )

llama_QA_system_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow:\n"
    "1. Never directly reference the given context in your answer.\n"
    "2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    "Context information is below.\n"
    "---------------------\n"
)

llama_QA_prompt = (
    f"{llama_QA_system_prompt} "
    "{context}\n"
    "---------------------\n"
    # "Given the context information and not prior knowledge, answer the query. Note that only answer questions without explanation.\n"
    "Given the context information and not prior knowledge, please answer the question based on the context. The answer to the question is a word or entity. If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation.\n"
    "Question: {query}\n"
    "Answer:\n"
)
# for multihop question
# "Below is a question followed by some context from different sources. Please answer the question based on the context. The answer to the question is a word or entity. If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation."

llama_QA_prompt_template = PromptTemplate(
    llama_QA_prompt,
    prompt_type=PromptType.SUMMARY,
)

llama_QA_graph_system_prompt = (
    # "You are an expert Q&A system that is trusted around the world. "
    # "I will provide you with context information. Please read and understand it thoroughly before answering the query. "
    # "Note, do not use prior knowledge to answer the query. "
    # "Always answer the query using the provided context information, and not prior knowledge. "
    # "Answer the query using the provided context information, and not prior knowledge. "
    # "Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    # "Some rules to follow:\n"
    # "1. Never directly reference the given context in your answer.\n"
    # "Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    "Context information is below.\n"
    "---------------------\n"
    "The following are knowledge sequence in max depth 2 in the form of directed graph like:\n"
    "`subject -[predicate]->, object, <-[predicate_next_hop]-, object_next_hop ...` extracted based on key entities as subject:\n"
)

llama_QA_graph_prompt = (
    # f"{llama_QA_graph_system_prompt}"
    f"{llama_QA_system_prompt} "
    "{context}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, answer the query. Note that only answer questions without explanation.\n"
    "Query: {query}\n"
    # "Given the context information answer the query.\n"
    "Answer:"
)

llama_QA_graph_prompt_template = PromptTemplate(
    llama_QA_graph_prompt,
    prompt_type=PromptType.SUMMARY,
)

# """
# A question is provided below. Given the question, extract up to {max_keywords} keywords from the text. Focus on extracting the keywords that we can use to best lookup answers to the question. Avoid stopwords.

# Note, only response the results, do not say any word or explain. The final response must be in the following comma-separated format: 'KEYWORDS: <keywords>

# Question: "{question}"
# """

llama3_keyword_extract_prompt = """
A question is provided below. Given the question, extract up to {max_keywords} keywords from the text. Focus on extracting the keywords that we can use to best lookup answers to the question. Avoid stopwords.

Your final response must be in the following comma-separated format: 'KEYWORDS: <keywords>

### Example:
**Input:**
Question: "What is the capital of France?"

**Output:**
Keywords: capital, France

### Task:
Your task is to extract keywords from the question, only response the results, do not say any word or explain.

**Input:**
Question: "{question}"

**Output:**
Keywords:
"""

llama_keyword_extract_prompt = (
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format, and start with KEYWORDS:'\n"
    # "Only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "question: {question}\n"
    "---------------------\n"
)

llama_keyword_extract_prompt_template = PromptTemplate(
    llama_keyword_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

gemma_extract_prompt = (
    "<start_of_turn>user\n"
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
    "---------------------\n"
    "question: {question}\n"
    "---------------------\n"
    "<end_of_turn>\n"
    "<start_of_turn>model\n"
)

gemma_keyword_extract_prompt_template = PromptTemplate(
    gemma_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

# "Note, result should be in the following comma-separated format, and start with 'SYNONYMS:'\n"
# "Provide all synonyms for a keyword in comma-separated format: 'SYNONYMS: <synonyms>'\n"
# "SYNONYMS: "

llama_synonym_expand_prompt = (
    "Generate synonyms or possible form of keywords up to {max_keywords} in total, "
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n"
)

llama_synonym_expand_prompt_template = PromptTemplate(
    llama_synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

gemma_synonym_expand_prompt = (
    # "<start_of_turn>user\n"
    "<start_of_turn>user\n"
    "Generate synonyms or possible form of keywords up to {max_keywords} in total,"
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n"
    "<end_of_turn>\n"
    "<start_of_turn>model\n"
    # "SYNONYMS: <end_of_turn>\n"
    # "<start_of_turn>model\n"
)

gemma_synonym_expand_prompt_template = PromptTemplate(
    gemma_synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

# synonmys: ['Rory mcilroy', 'New venture', 'Tiger woods', 'Venture', 'Rory', 'New', 'Mcilroy', 'Woods', 'Tiger']

# KEYWORDS: Release Date, PlayStation, Release, PlayStation VR2, Headset, Sony, Date, VR2
# SYNONYMS: Release Day, PS, Launch, PSVR2, HMD, Sony Corp., Launch Date, Virtual Reality Headset 2

generate_question_prompt = (
    "We have provided HOT TIP below. \n"
    "---------------------\n"
    "{content}"
    "\n---------------------\n"
    "Please simulate users asking similar questions to llm during the same time period by using the hotspot information I have given. Generate 5 questions with similarities and corresponding answers, eache in one line and start with 'Question:', 'Answer:'\n"
)

generate_question_prompt_template = PromptTemplate(
    generate_question_prompt,
    prompt_type=PromptType.CUSTOM,
)

# generate_similary_question_prompt = (
#     "I will provide you with a question, and I would like you to generate one similar question based on the topic or theme of the original question. The similar question should be varied in wording but maintain the core focus of the original question. \n"
#     "Here is an example\n"
#     "---------------------\n"
#     "Original Question: What are the health benefits of eating apples?\n"
#     "Similar Question: How does consuming apples affect your health?\n"
#     "---------------------\n"
#     "Original Question: {question}, please generate a Similar Question.\n"
#     "Note, the answer should start with 'Similar Question: ''.\n")

generate_similary_question_prompt = (
    "I will provide you with a question, and I would like you to generate one similar question based on the topic or core meaning of the original question. The similar question should rephrase the original question but maintain its core focus.\n"
    "Here is an example\n"
    "---------------------\n"
    "Original Question: Which team won the title?\n"
    "Similar Question: Which team secured the championship?\n"
    "---------------------\n"
    "Original Question: {question}, please generate a similar question.\n"
    "Note, the answer should start with 'Similar Question: ''.\n"
)

generate_similary_question_prompt_template = PromptTemplate(
    generate_similary_question_prompt,
    prompt_type=PromptType.CUSTOM,
)

llama3_keyword_synonyms_prompt_template = """
Given the user query below, identify the main keywords, important entities, and relevant concepts that could be used for knowledge graph search. Additionally, for each extracted keyword or entity, generate a list of possible synonyms or related terms to increase the matching probability.

Your final response must be a single JSON object in the following format and should not include any additional text or explanations:
**Output:**
```json
{{
    "Keywords": ["keyword_1", "keyword_2", ...],
    "Synonyms": {{
        "keyword_1": ["synonym_1", "synonym_2", ...],
        "keyword_2": ["synonym_1", "synonym_2", ...],
        ...
    }}
}}
```

### Example:
**Input:**
Question: “What is the capital of France?”

**Output:**
```json
{{
    "Keywords": ["capital", "France"],
    "Synonyms": {{
        "capital": ["main city", "metropolis", "seat of government"],
        "France": ["French Republic", "Hexagon", "Country in Europe"],
    }}
}}
```

### Task:
Your task is to extract up to {max_keywords} keywords from the question and generate their synonyms. Return only the JSON object and nothing else.

**Input:**
Question: "{question}"

**Output:**
"""

llama3_keyword_prompt_template = """
Given the user query below, identify the main keywords, important entities, and relevant concepts that could be used for knowledge graph search.

Your final response must be a single JSON object in the following format and should not include any additional text or explanations:
**Output:**
```json
{{
    "Keywords": ["keyword_1", "keyword_2", ...]
}}
```

### Example:
**Input:**
Question: “What is the capital of France?”

**Output:**
```json
{{
    "Keywords": ["capital", "France"]
}}
```

### Task:
Your task is to extract up to {max_keywords} keywords from the question. Return only the JSON object and nothing else.

**Input:**
Question: "{question}"

**Output:**
"""


def test_generate_question_from_content(llm):

    content = (
        "On 8 March, the NBA officially announced that Phoenix will officially be the host city for the 2027 All-Star Game."
        " The 76th NBA All-Star Game will be held on 22 February 2027 at the Footprint Center, home of the Phoenix Suns."
        " This will be the fourth time Phoenix has hosted an All-Star event, after it did so in 1975, 1995 and 2009."
        " NBA President Adam Shaw announced the news today at a press conference at Sun Footprint Center Arena,"
        " followed by Phoenix Suns owner Matt Matt Ishbia addressing the media: Phoenix can give you the ultimate basketball"
        " experience, and we're excited for fans from all over the world to experience our home arena, where we'll deliver"
        " an NBA All-Star Weekend like no other, showcasing the passion of our city, and everything we're building."
        " Thank you to the NBA and all of Phoenix for working so hard to bring this great event to us and giving us the"
        " opportunity to showcase it to the world."
        " The exact schedule is 19 February local time, with All-Star Weekend kicking off with the Rookie Game, where many"
        " of the new stars and live events will be featured all throughout the day."
        " The Skills Competition, Three-Point Contest and Slam Dunk Contest will follow on February 20, and the All-Star Game"
        " officially kicks off on February 21, when the NBA will also host events for fans of all ages in Phoenix, including"
        " the NBA All-Star Workout, All-Star Celebrity Game and All-Star Fan Fest, which will offer basketball programming and"
        " entertainment that will create a variety of up-close-and-personal interactions between fans and the stars of the NBA."
        " The NBA League will also continue to engage closely with the community during the 2027 All-Star Game, providing"
        " thousands of children with safeguarded supplies through a variety of charitable organisations."
    )

    # print(generate_question_prompt_template)

    prompt = generate_question_prompt_template.format(content=content)
    response = llm.complete(prompt).text
    print_text(f"{prompt}\n", color="yellow")
    print_text(f"{response}\n", color="green")


def test_generate_same_question(llm):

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
        prompt = generate_similary_question_prompt_template.format(question=question)
        response = llm.complete(prompt).text
        print_text(f"{prompt}\n", color="yellow")
        print_text(f"{response}\n", color="green")


def test_extract_keyword(llm):
    questions = [
        "How much did Avatar: The Way of Water earn in its debut weekend at U.S.?",
        "When was the Final Fantasy Pixel Remaster Series be released on Nintendo Switch?",
        "What movie won the Oscar for Best Animated Film in 2023?",
        "Who discovered asteroid 2022 YG?",
        "Which team won the Peach Bowl 2022?",
        "Which team won the 2023 Desert Hockey Classic?",
        "What is the price of Microsoft 365 Basic per month?",
    ]

    # llama3_2_keyword_extract_prompt = (
    #     "A question is provided below. Given the question, extract up to {max_keywords} "
    #     "keywords from the text. Focus on extracting the keywords that we can use "
    #     "to best lookup answers to the question. Avoid stopwords.\n"
    #     "Note, result should be in the following comma-separated format, and start with KEYWORDS:'\n"
    #     "Only response the results, do not say any word or explain.\n"
    #     "---------------------\n"
    #     "question: {question}\n"
    #     "---------------------\n")

    # llama3_2_keyword_extract_prompt = (
    #     "Extract up to {max_keywords} relevant keywords from the following question to facilitate entity matching in a knowledge graph. The keywords should focus on the core entities, actions, and important descriptors mentioned. Separate each keyword with a comma. \n"
    #     "Question: {question}\n"
    #     "Keywords (up to 5, comma-separated):\n")

    timer = Timer(verbose=True)
    for question in questions:
        print(f"question_{question}")
        # prompt = llama3_2_keyword_extract_prompt.format(question=question,
        #                                                 max_keywords=5)

        # prompt = llama3_keyword_synonyms_prompt_template.format(
        #     question=question, max_keywords=5)

        prompt = llama3_keyword_prompt_template.format(
            question=question, max_keywords=5
        )
        # prompt = llama3_keyword_extract_prompt.format(question=question, max_keywords=5)

        with timer.timing("extract keywords"):
            # output = llm.complete(prompt)
            # output = extract_json_str(output)
            # parsed_output = json.loads(output)
            # keywords_list = parsed_output.get("Keywords", [])
            # synonyms_list = [synonym for synonyms in parsed_output.get("Synonyms", {}).values() for synonym in synonyms]
            # print("Keywords:", keywords_list)
            # print("Synonyms:", synonyms_list)

            retry = 3
            while retry > 0:
                try:
                    output = llm.complete(prompt)
                    output = extract_json_str(output)
                    parsed_output = json.loads(output)
                    assert "Keywords" in parsed_output or "Synonyms" in parsed_output
                    keywords_list = parsed_output.get("Keywords", [])
                    synonyms_list = [
                        synonym
                        for synonyms in parsed_output.get("Synonyms", {}).values()
                        for synonym in synonyms
                    ]

                    print("Keywords:", keywords_list)
                    print("Synonyms:", synonyms_list)
                    break
                except Exception as e:
                    print(f"JSON format error: {e}")
                    retry -= 1  # Decrement the retry counter
    print(timer.summary())


# Response only with JSON in a format where we can jsonify in python and feed directly into  cy.add(data); to display a graph on the front-end.
# Make sure the target and source of edges match an existing node.
# Do not include the markdown triple quotes above and below the JSON, jump straight into it with a curly bracket.

if __name__ == "__main__":
    # llm_env = OllamaEnv(llm_mode_name=args.llm, port=args.port)
    from utils.llm_env import OllamaEnv

    # llm_env = OllamaEnv(llm_mode_name='llama3.1:70b', port=11434)
    llm_env = OllamaEnv(llm_model_name="llama3.2:3b", port=11434)
    # llm_env = OllamaEnv(llm_model_name='llama3.2:3b', port=11434)
    # llm_env = OllamaEnv(llm_model_name='llama3.1:70b', port=11434)
    test_extract_keyword(llm_env)
