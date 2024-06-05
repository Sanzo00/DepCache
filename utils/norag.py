import os
import json
import time
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from utils.base import file_exist


def checkanswer(prediction, ground_truth, verbose=False):

    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if isinstance(instance, list):
            flag = False
            instance = [i.lower() for i in instance]
            for i in instance:
                if i in prediction:
                    flag = True
                    break
        else:
            instance = instance.lower()
            if instance not in prediction:
                flag = False
        labels.append(int(flag))

    return labels


def get_accuracy(labels):
    tt = 0
    for label in labels:
        if 0 not in label and 1 in label:
            tt += 1
    return tt / len(labels)


def get_rgb_questions_answer():
    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/data/rgb/en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


def run_one(llm, id, question, answer):

    prompt = f"""
You are a helpful, respectful, and honest assistant. Please help me answer the questions below.
---------------------
{question}
---------------------
"""

    print_text(f"prompt_{id}: {prompt}\n", color='yellow')

    time_llm = -time.time()
    response = llm.complete(prompt).text
    time_llm += time.time()
    print_text(f"response_{id}: {response}\n", color='green')

    label = checkanswer(response, answer)
    print_text(f"quesition_{id}: {question}\n", color='green')
    print_text(f"answer_{id}: {answer}\n", color='green')
    print_text(f"label_{id}: {label}\n", color='green')

    print_text(f'run_time(generate): {time_llm:.3f}\n', color='red')
    print()

    return label


if __name__ == '__main__':
    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:70b', port=11434, timeout=200)
    llm = llm_env.llm

    questions, answers = get_rgb_questions_answer()

    norag_labels = []
    for id in range(0, 300):

        norag_labels.append(run_one(llm, id, questions[id], answers[id]))

    norag_acc = get_accuracy(norag_labels)

    print(f'labels:  {len(norag_labels)}, accuracy: {norag_acc:.3f}')
