from datasets import load_dataset

dataset = load_dataset("alexfabbri/multi_news")


def get_multi_news_data():
    train_documents = dataset["train"]["document"]
    train_summarys = dataset["train"]["summary"]

    return train_documents, train_summarys


# 1. 生成训练所需要的数据格式，主要是生成context字段
# 参考：/home/yuanh/rag-cache/depattn/cache/train_data
# 只需要这几个字段（id, context, question, answer, generated）
# question：可以生成一个固定的问题，例如，请总结上面的内容，生成一段话。
# 其中answer和generated相同，设置为summary即可
# context字段，需要调用llm，从document生成类似的2hop的知识图谱检索路径，（可以通过设置提示词来完成）。
# 提示词的构建和LLM的调用参考： https://github.com/Sanzo00/RAGManager/blob/main/data/extract_triplet.py


if __name__ == "__main__":
    docs, smys = get_multi_news_data()

    print(docs[0])
    print(smys[0])
