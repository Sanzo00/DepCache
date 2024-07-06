import time
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from data.rgb_info import get_rgb_questions_answer
from data.rgb_info import checkanswer, get_accuracy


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
