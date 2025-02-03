# from llama_index.llms.openai import OpenAI
import json
import logging
import sys

# from llama_index_client import OpenAiEmbedding
from llama_index.core import PromptTemplate
from llama_index.readers.wikipedia import WikipediaReader

# from llama_index.core import download_loader
from utils.openai_env import OpenAIEnv

# from llama_index.core import (
# download_loader,
# load_index_from_storage,
# VectorStoreIndex,
# KnowledgeGraphIndex,
# StorageContext,
# ServiceContext,
# SimpleKeywordTableIndex,
# )

# WikipediaReader = download_loader("WikipediaReader")
loader = WikipediaReader()
wiki_pages = ["Nicolas_Cage", "The_Best_of_Times_(1981_film)", "Leonardo DiCaprio"]


def get_wiki_docs(wiki_pages):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    logging.info(
        f"Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}"
    )
    return wiki_documents


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    # docs = get_wiki_docs(wiki_pages)
    openai_env = OpenAIEnv()
    llm = openai_env.llm
    response = llm.complete("Stephen Curry is ")
    print(response)

    template = (
        "We have provided HOT TIP below. \n"
        "---------------------\n"
        "{HOT_TIP}"
        "\n---------------------\n"
        "Please simulate users asking similar questions to llm during the same time period by using the hotspot information I have given. Generate 5 questions with similarities and corresponding answers\n"
    )
    qa_template = PromptTemplate(template)
    prompt = qa_template.format(
        HOT_TIP=(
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
    )
    print("Formatted Prompt:")
    print(prompt)

    print("LLM Output:")
    answer = llm.complete(prompt).text
    print(answer)

    qa_pairs = answer.strip().split("\n\n")

    # 解析问题和答案，构造JSON结构
    qa_list = []
    for i, qa in enumerate(qa_pairs, start=1):
        lines = qa.split("\n")
        user_line = lines[0]
        answer_line = lines[1] if len(lines) > 1 else ""

        # 提取问题和答案文本
        user_question = user_line.split(": ", 1)[1] if ": " in user_line else ""
        answer_text = answer_line.split(": ", 1)[1] if ": " in answer_line else ""

        # 构造字典
        qa_dict = {"id": i, "user": user_question, "answer": answer_text}
        qa_list.append(qa_dict)

    # 指定要保存JSON数据的文件路径
    file_path = "qa_data.json"

    # 将数据写入JSON文件
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(qa_list, f, ensure_ascii=False, indent=4)

    print(f"Data has been successfully saved to {file_path}")
