# import argparse
import json
import os
# from utils.base import file_exist
# from llama_index.core.utils import print_text
from data.paths import SQUAD_DATAPATH
import random

from utils import checkanswer
from utils import get_accuracy


def get_squad_info(name='train', version='1.1', num=None):
    """
    Returns:
        paragraph_list, question_list, answer_list
        其中question和answer的每个元素是个list, 表示paragraph对应的问题和答案

    """

    data_file = os.path.join(SQUAD_DATAPATH, f'{name}-v{version}.json')

    with open(data_file, 'r', encoding='utf-8') as file:
        data_json = json.load(file)

    data = data_json['data']
    version = data_json['version']
    print(f'article: {len(data)}, version: {version}')

    if num:
        print(f'sample {num} articles.')
        random.seed(2000)
        data = random.sample(data, num)

    context = []
    questions = []
    answers = []

    for article_ix, article in enumerate(data):
        # print('article', article.keys())
        # print(article['title'], len(article['paragraphs']))
        for para_ix, para in enumerate(article['paragraphs']):
            # print("%s-%d-para-%d" % ('train', article_ix, para_ix))
            qas = para['qas']
            para_questions = [qa['question'] for qa in qas]
            para_answers = [[answers['text'] for answers in qa['answers']]
                            for qa in qas]
            filter_answers = [list(set(answers)) for answers in para_answers]
            assert isinstance(para['context'], str)
            context += [para['context']]
            questions += [para_questions]
            answers += [filter_answers]

    print(
        f'article: {len(data)}, paragraphs: {len(context)}, questions: {sum([len(x) for x in questions])}, answers: {sum([len(x) for x in answers])}'
    )

    return context, questions, answers


def merge_eval(main_eval, new_eval, prefix):
    for k in new_eval:
        main_eval['%s_%s' % (prefix, k)] = new_eval[k]


def make_precision_recall_eval(scores,
                               na_probs,
                               num_true_pos,
                               qid_to_has_ans,
                               out_image=None,
                               title=None):
    qid_list = sorted(na_probs, key=lambda k: na_probs[k])
    true_pos = 0.0
    cur_p = 1.0
    cur_r = 0.0
    precisions = [1.0]
    recalls = [0.0]
    avg_prec = 0.0
    for i, qid in enumerate(qid_list):
        if qid_to_has_ans[qid]:
            true_pos += scores[qid]
        cur_p = true_pos / float(i + 1)
        cur_r = true_pos / float(num_true_pos)
        if i == len(qid_list) - 1 or na_probs[qid] != na_probs[qid_list[i +
                                                                        1]]:
            # i.e., if we can put a threshold after this point
            avg_prec += cur_p * (cur_r - recalls[-1])
            precisions.append(cur_p)
            recalls.append(cur_r)
    return {'ap': 100.0 * avg_prec}


def run_precision_recall_analysis(main_eval, exact_raw, f1_raw, na_probs,
                                  qid_to_has_ans, out_image_dir):
    if out_image_dir and not os.path.exists(out_image_dir):
        os.makedirs(out_image_dir)
    num_true_pos = sum(1 for v in qid_to_has_ans.values() if v)
    if num_true_pos == 0:
        return
    pr_exact = make_precision_recall_eval(
        exact_raw,
        na_probs,
        num_true_pos,
        qid_to_has_ans,
        out_image=os.path.join(out_image_dir, 'pr_exact.png'),
        title='Precision-Recall curve for Exact Match score')
    pr_f1 = make_precision_recall_eval(
        f1_raw,
        na_probs,
        num_true_pos,
        qid_to_has_ans,
        out_image=os.path.join(out_image_dir, 'pr_f1.png'),
        title='Precision-Recall curve for F1 score')
    oracle_scores = {k: float(v) for k, v in qid_to_has_ans.items()}
    pr_oracle = make_precision_recall_eval(
        oracle_scores,
        na_probs,
        num_true_pos,
        qid_to_has_ans,
        out_image=os.path.join(out_image_dir, 'pr_oracle.png'),
        title='Oracle Precision-Recall curve (binary task of HasAns vs. NoAns)'
    )
    merge_eval(main_eval, pr_exact, 'pr_exact')
    merge_eval(main_eval, pr_f1, 'pr_f1')
    merge_eval(main_eval, pr_oracle, 'pr_oracle')


def test_accuracy():
    sample_questions = questions[0][:3]
    sample_answers = answers[0][:3]

    print(sample_questions)
    print(sample_answers)

    my_answers = [
        'Denver James',  # 'Denver Broncos'
        'Carolina Panthers',
        "Levi's Stadium Francisco",
    ]

    labels = []

    for predict, truth in zip(my_answers, sample_answers):

        labels.append(checkanswer(prediction=predict, ground_truth=[truth]))

    print(labels)

    accuracy = get_accuracy(labels)
    print(accuracy)

    # # 创建 qid_to_has_ans 和 na_probs
    # qid_to_has_ans = {f'qid_{i}': True for i in range(num_samples)}  # 所有问题都是可回答的
    # na_probs = {f'qid_{i}': 0.0 for i in range(num_samples)}  # 假设没有不可回答的问题

    # # 构建 scores 字典
    # scores = {f'qid_{i}': 1.0 if my_answers[i] in sampled_answers[i] else 0.0 for i in range(num_samples)}

    # print(scores)

    # # 计算精确度和召回率
    # eval_results = make_precision_recall_eval(scores, na_probs, num_samples, qid_to_has_ans)

    # print("predict:", my_answers)
    # print("truth:", sampled_answers)
    # print(f'accuracy: {eval_results}')


if __name__ == '__main__':

    # article: 442, paragraphs: 18896, questions: 87599, answers: 87599
    # context, questions, answers = get_squad_info(name='train')  # 1177

    # context, questions, answers = get_squad_info(name='train', num=100)

    # article: 48, paragraphs: 2067, questions: 10570, answers: 10570
    context, questions, answers = get_squad_info(name='dev')  # 1169

    # get_squad_info(name='train', version='2.0')
    # get_squad_info(name='dev', version='2.0')

    # context, questions, answers = get_squad_info(name='train', num=100)
    # get_squad_info(name='train', version='2.0')
    # get_squad_info(name='dev', version='2.0')

    test_accuracy()
