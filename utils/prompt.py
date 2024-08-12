from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType
# from litellm import completion
from llama_index.core.utils import print_text
# from utils.llm_env import OllamaEnv

#  "A question is provided below. Given the question, extract up to {max_keywords} "
# "keywords from the text. Focus on extracting the keywords that we can use "
# "to best lookup answers to the question. Avoid stopwords.\n"
# "Note, result should be in the following comma-separated format, and start with 'KEYWORDS:'\n"
# # "Only response the results, do not say any word or explain.\n"
# # "---------------------\n"
# "question: {question}\n"
llama_keyword_extract_prompt = (
    # "A question is provided below. Given the question, extract up to {max_keywords} "
    # "keywords from the text. Focus on extracting the keywords that we can use "
    # "to best lookup answers to the question. Avoid stopwords.\n"
    # "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>'\n"
    # # "Only response the results, do not say any word or explain.\n"
    # "---------------------\n"
    # "question: {question}\n"
    # "---------------------\n"
    # # "KEYWORDS: "
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format, and start with KEYWORDS:'\n"
    # "Only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "question: {question}\n"
    "---------------------\n")
llama_keyword_extract_prompt_template = PromptTemplate(
    llama_keyword_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

#    # "Some keywords are provided below. Generate up to {max_keywords} synonyms for them. "
#     "Some words are provided below, extract up to {max_keywords} synonyms. "
#     "Consider capitalization, pluralization, common expressions, etc.\n"
#     "Note, result should be in the following comma-separated format, and start with 'SYNONYMS:'\n"
#     # "Provide all synonyms for a keyword in comma-separated format: 'SYNONYMS: <synonyms>'\n"
#     # "---------------------\n"
#     "words: {question}\n"
#     # "---------------------\n"

llama_synonym_expand_prompt = (
    # "Generate synonyms or possible form of keywords up to {max_keywords} in total, "
    # "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    # "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # # "Only response the results, do not say any word or explain.\n"
    # "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    # "---------------------\n"
    # "KEYWORDS: {question}\n"
    # "---------------------\n"
    # # "SYNONYMS: "
    "Generate synonyms or possible form of keywords up to {max_keywords} in total, "
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n")

llama_synonym_expand_prompt_template = PromptTemplate(
    llama_synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

llama_summarize_prompt = (
    "A passage is provided below along with a user query. Summarize the passage concisely, capturing the main points "
    "and essential details relevant to the query while avoiding unnecessary information. Ensure the summary is "
    "clear and coherent.\n"
    "Note, the result should be a single paragraph and should start with SUMMARY:\n"
    "---------------------\n"
    "query: {query}\n"
    "---------------------\n"
    "chunk_text:{chunk_text}"
    # "SUMMARY: "
)
llama_summarize_prompt_template = PromptTemplate(
    llama_summarize_prompt,
    prompt_type=PromptType.SUMMARY,
)

llama_QA_system_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow:\n"
    "1. Never directly reference the given context in your answer.\n"
    "2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    "Context information is below.\n"
    "---------------------\n")

# llama_QA_prompt = (
#     f"{llama_QA_system_prompt} "
#     "{context}\n"
#     "---------------------\n"
#     "Given the context information and not prior knowledge, answer the query. Note that only answer questions without explanation.\n"
#     "Query: {query}\n"
#     "Answer:\n")

llama_QA_prompt = (
    f"{llama_QA_system_prompt} "
    "{context}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, please answer the question based on the context. The answer to the question is a word or entity. If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation.\n"
    "Question: {query}\n"
    "Answer:\n")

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
    "Answer:")

llama_QA_graph_prompt_template = PromptTemplate(
    llama_QA_graph_prompt,
    prompt_type=PromptType.SUMMARY,
)

command_keyword_extract_prompt = (
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format, and start with KEYWORDS:'\n"
    # "Only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "question: {question}\n"
    "---------------------\n"
    # "KEYWORDS: "
)
command_keyword_extract_prompt_template = PromptTemplate(
    command_keyword_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

command_synonym_expand_prompt = (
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
    # "SYNONYMS: "
)

command_synonym_expand_prompt_template = PromptTemplate(
    command_synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

# "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>, only response the results, do not say any word or explain.\n"

gemma_synonym_expand_prompt = (
    # "<start_of_turn>user\n"
    "Generate synonyms or possible form of keywords up to {max_keywords} in total,"
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "<start_of_turn>user\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n"
    "<end_of_turn>\n"
    "<start_of_turn>model\n"

    # "---------------------\n"
    # "KEYWORDS: {question}\n"
    # "---------------------\n"
    # "SYNONYMS: \n"
    # "<end_of_turn>\n"
    # "<start_of_turn>model\n"
)

gemma_synonym_expand_prompt_template = PromptTemplate(
    gemma_synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

# <start_of_turn>user
# What is a good place for travel in the US?<end_of_turn>
# <start_of_turn>model
# California.<end_of_turn>
# <start_of_turn>user
# What can I do in California?<end_of_turn>
# <start_of_turn>model

# synonmys: ['Rory mcilroy', 'New venture', 'Tiger woods', 'Venture', 'Rory', 'New', 'Mcilroy', 'Woods', 'Tiger']

# KEYWORDS: Release Date, PlayStation, Release, PlayStation VR2, Headset, Sony, Date, VR2
# SYNONYMS: Release Day, PS, Launch, PSVR2, HMD, Sony Corp., Launch Date, Virtual Reality Headset 2

gemma_extract_prompt = (
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
    # # "Only response the results, do not say any word or explain.\n"
    # "<start_of_turn>user\n"
    # "---------------------\n"
    # "question: What is the new venture launched by Tiger Woods and Rory McIlroy?\n"
    # "---------------------\n"
    # "<end_of_turn>\n"
    # "<start_of_turn>model\n"
    # "KEYWORDS: Rory McIlroy, new venture, Tiger Woods, venture, Rory, new, McIlroy, Woods, Tiger\n"
    # "<end_of_turn>\n"
    "<start_of_turn>user\n"
    "---------------------\n"
    "question: {question}\n"
    "---------------------\n"
    "<end_of_turn>\n"
    "<start_of_turn>model\n"
    # "KEYWORDS: \n"
    # "<end_of_turn>\n"
    # "<start_of_turn>model\n"
)

gemma_keyword_extract_prompt_template = PromptTemplate(
    gemma_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

generate_question_from_content_prompt = (
    "We have provided HOT TIP below. \n"
    "---------------------\n"
    "{content}"
    "\n---------------------\n"
    "Please simulate users asking similar questions to llm during the same time period by using the hotspot information I have given. Generate 5 questions with similarities and corresponding answers, eache in one line and start with 'Question:', 'Answer:'\n"
)

generate_question_from_content_prompt_template = PromptTemplate(
    generate_question_from_content_prompt,
    prompt_type=PromptType.CUSTOM,
)

# generate_same_question_prompt = (
#     "I will provide you with a question, and I would like you to generate one similar question based on the topic or theme of the original question. The similar question should be varied in wording but maintain the core focus of the original question. \n"
#     "Here is an example\n"
#     "---------------------\n"
#     "Original Question: What are the health benefits of eating apples?\n"
#     "Similar Question: How does consuming apples affect your health?\n"
#     "---------------------\n"
#     "Original Question: {question}, please generate a Similar Question.\n"
#     "Note, the answer should start with 'Similar Question: ''.\n")

generate_same_question_prompt = (
    "I will provide you with a question, and I would like you to generate one similar question based on the topic or core meaning of the original question. The similar question should rephrase the original question but maintain its core focus.\n"
    "Here is an example\n"
    "---------------------\n"
    "Original Question: Which team won the title?\n"
    "Similar Question: Which team secured the championship?\n"
    "---------------------\n"
    "Original Question: {question}, please generate a similar question.\n"
    "Note, the answer should start with 'Similar Question: ''.\n")

generate_same_question_prompt_template = PromptTemplate(
    generate_same_question_prompt,
    prompt_type=PromptType.CUSTOM,
)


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

    # print(generate_question_from_content_prompt_template)

    prompt = generate_question_from_content_prompt_template.format(
        content=content)
    response = llm.complete(prompt).text
    print_text(f'{prompt}\n', color='yellow')
    print_text(f'{response}\n', color='green')


def test_generate_same_question(llm):

    questions = [
        'How much did Avatar: The Way of Water earn in its debut weekend at U.S.?',
        'When was the Final Fantasy Pixel Remaster Series be released on Nintendo Switch?',
        'What movie won the Oscar for Best Animated Film in 2023?',
        'Who discovered asteroid 2022 YG?',
        'Which team won the Peach Bowl 2022?',
        'Which team won the 2023 Desert Hockey Classic?',
        'What is the price of Microsoft 365 Basic per month?',
    ]

    for question in questions:
        prompt = generate_same_question_prompt_template.format(
            question=question)
        response = llm.complete(prompt).text
        print_text(f'{prompt}\n', color='yellow')
        print_text(f'{response}\n', color='green')


# def kg_prompt():

# text = "old king cole was a merry old soul, and a merry old soul was he; He called for his pipe, and he called for his bowl, And he called for his fiddlers three. Every fiddler he had a fiddle, And a very fine fiddle had he; Oh, there's none so rare, as can compare, With King Cole and his fiddlers three."

# messages = [{
#     "role": "user",
#     "content": f"{text}"
# }, {
#     "role":
#     "system",
#     "content":
#     """
#                 You are an AI expert specializing in knowledge graph creation with the goal of capturing relationships based on a given input or request.
#                 Based on the user input in various forms such as paragraph, email, text files, and more.
#                 Your task is to create a knowledge graph based on the input.
#                 Nodes must have a label parameter. where the label is a direct word or phrase from the input.
#                 Edges must also have a label parameter, where the label is a direct word or phrase from the input.
#                 Response only with JSON in a format where we can jsonify in python and feed directly into  cy.add(data); to display a graph on the front-end.
#                 Make sure the target and source of edges match an existing node.
#                 Do not include the markdown triple quotes above and below the JSON, jump straight into it with a curly bracket.
#                 """
# }]

#     response = completion(model="ollama/llama3:8b",
#                           messages=[{
#                               "content": "respond in 20 words. who are you?",
#                               "role": "user"
#                           }],
#                           api_base="http://localhost:11435")

#     print(response)

if __name__ == '__main__':
    # llm_env = OllamaEnv(llm_mode_name=args.llm, port=args.port)
    from utils.llm_env import OllamaEnv
    llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)

    # kg_prompt()
    pass
