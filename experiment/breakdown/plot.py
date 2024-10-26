import json
import os
from transformers import AutoTokenizer
# import datetime
import numpy as np
# from transformers import AutoTokenizer
# from data.rgb_info import get_rgb_questions_answer
# from utils import checkanswer
# from data.multihop_info import (get_multihop_questions_answer,
# multihop_checkanswer)
# from utils.base import get_date_now
# from database.milvus import MilvusDB
# from database.nebulagraph import NebulaDB
# from database.nebulagraph import NebulaDB
# from tqdm import tqdm
# import argparse
# import json
from utils import read_json
# import re
# import time
# import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab
from utils import file_exist


def encode(text, tokenizer: AutoTokenizer, add_special_tokens=True):
    # Encode the text using the tokenizer, with optional special tokens
    return tokenizer.encode(text, add_special_tokens=add_special_tokens)


def generate_log_filename(dataset, limit, entnum, model):
    return f"log/{dataset}_ent{entnum}_limit{limit}_pruning0_{model}.json"


def read_log_files_by_params(limit_values, entnum_values, datasets, models):
    log_data = {}

    for dataset in datasets:
        for limit in limit_values:
            for entnum in entnum_values:
                for model in models:
                    log_file = generate_log_filename(dataset, limit, entnum,
                                                     model)
                    if os.path.exists(log_file):
                        try:
                            with open(log_file, 'r') as file:
                                data = json.load(file)
                                log_data[log_file] = data
                        except Exception as e:
                            print(f"Error reading {log_file}: {e}")
                    else:
                        print(f"File {log_file} does not exist.")

    return log_data


# 调用函数读取日志文件
# logs = read_log_files_by_params(limit_values, entnum_values, datasets, models)


def parse_time(file_path):
    print(f"parsing {file_path}")
    data = read_json(file_path)

    print(f'read {len(data)} items')

    # "load_time": 0.037292348,
    # "prefill_time": 0.445093,
    # "decode_time": 0.038113,
    # "prompt_len": 1472,
    # "generate_len": 4,
    # "id": 0,
    # "question": ,
    # "answer": "Sam Altman",
    # "response": "Elon Musk",
    # "label"
    # "nodes_text"
    # "retrieve_extract_entities": 1.077660083770752,
    # "retrieve_graph_query": 0.14850091934204102,
    # "retrieve_clean_rel_map": 0.0025224685668945312,
    # "retrieve_graph_postprocess": 0.00037479400634765625,
    # "retrieve": 1.2292969226837158,
    # "generate": 0.6691932678222656,
    # "retrieve_sum": 1.2290582656860352,
    # "prefill": 0.445093,
    # "decode": 0.038113

    # '/home/hdd/model/LLama-2-7b-chat-hf'

    llama_tokenizer = AutoTokenizer.from_pretrained(  # noqa: F841
        '/home/hdd/model/Llama3.1-8B-hf')

    data = data[3:]
    # results = []

    retrieve_generate = []
    for item in data:
        if 'label' not in item:
            continue
        id = item.get('id', None)  # noqa: F841
        # extract_entities = item.get('retrieve_extract_entities', None)
        # graph_query = item.get('retrieve_graph_query', None)
        # clean_rel_map = item.get('retrieve_clean_rel_map', None)
        # graph_postprocess = item.get('retrieve_graph_postprocess', None)
        retrieve_time = item.get('retrieve_sum', None)
        # generate = item.get('generate', None)
        # generate_time = item.get('generate_time', None)
        # knowledge_sequence = item.get('knowledge_sequence', None)
        # entities = item.get('entities', None)
        prefill_time = item.get('prefill_time', None)
        decode_time = item.get('decode_time', None)
        # prompt_len = item.get('prompt_len', None)
        # generate_len = item.get('generate_len', None)
        # response: str = item.get('response', None)
        # generate_token = encode(response, llama_tokenizer, add_special_tokens=True)

        generate_time = decode_time + prefill_time
        retrieve_generate.append((retrieve_time, generate_time))
        # print(f'retrieve {retrieve_time}, generate {generate_time}')
        # print(f'prompt_len {prompt_len}, generate_len {generate_len}, generate token {len(generate_token)}')

    # print(retrieve_generate[:3])

    import numpy as np
    retrieve_generate = np.array(retrieve_generate)
    retrieve = np.average(retrieve_generate[:, 0])
    generate = np.average(retrieve_generate[:, 1])

    return retrieve, generate


def plot_bar(plot_params,
             my_params,
             Y,
             label,
             xlabel,
             ylabel,
             xticks=None,
             figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    # colors = my_params['colors']
    # hatchs = my_params['hatchs']  # noqa F841

    fig, ax = plt.subplots()

    n = len(Y)
    ind = np.arange(n)  # the x locations for the groups
    # pre_bottom = np.zeros(len(Y[0]))
    alpha = 1
    plt.bar(
        ind,
        Y,
        width,
        color='C1',
        # hatch=hatchs[i],
        alpha=alpha,
        label=label,
        # bottom=pre_bottom,
        linewidth=params['lines.linewidth'],
        edgecolor='black')

    plt.xticks(np.arange(n), xticks, rotation=0)

    ax.set_xticks(np.arange(n), xticks, rotation=0)
    ax.tick_params(axis='x', pad=5)
    ax.set_ylim(0, 100)
    # ax.plot(list(range(0,n,1)), [50] * (n))
    # ax.set_xlim(-0.5, 2.5)
    # ax.set_xlim(-0.5, 1.5)
    # print(ax.get_xlim())
    # exit(0)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax)
    ax.hlines(y=50,
              xmin=xmin,
              xmax=xmax,
              colors='gray',
              linestyles='--',
              label='_nolegend_')

    # ax.bar(ax.get_xlim()[0], 80, color='red')

    # plt.legend(labels,
    #            ncol=my_params['ncol'],
    #            bbox_to_anchor=my_params['anchor'],
    #            columnspacing=my_params['columnspacing'],
    #            labelspacing=my_params['labelspacing'],
    #            handletextpad=my_params['handletextpad'],
    #            handleheight=my_params['handleheight'],
    #            handlelength=my_params['handlelength']
    #            )

    plt.xlabel(xlabel, labelpad=2)
    plt.ylabel(ylabel, labelpad=2)

    # axes = plt.gca()
    ax.spines[['right', 'top']].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines['bottom'].set_linewidth(params['lines.linewidth'])
    ax.spines['left'].set_linewidth(params['lines.linewidth'])
    ax.spines['right'].set_linewidth(params['lines.linewidth'])
    ax.spines['top'].set_linewidth(params['lines.linewidth'])

    figpath = 'plot.pdf' if not figpath else figpath
    plt.savefig(
        figpath,
        dpi=1000,
        bbox_inches='tight',
        pad_inches=0,
        # pad_inches=0.05,
        format='pdf')
    print(figpath, 'is plot.')
    plt.close()


def plot_stack_bar(plot_params,
                   my_params,
                   Y,
                   labels,
                   xlabel,
                   ylabel,
                   ylim,
                   xticks=None,
                   figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    colors = my_params['colors']
    hatchs = my_params['hatchs']  # noqa F841

    fig, ax = plt.subplots()

    n = Y.shape[1]
    ind = np.arange(n)  # the x locations for the groups
    pre_bottom = np.zeros(len(Y[0]))
    for i, y in enumerate(Y):
        # alpha = 0.7 if 0 < i < 3 else 1
        alpha = 1
        plt.bar(
            ind,
            y,
            width,
            color=colors[i],
            # hatch=hatchs[i],
            alpha=alpha,
            label=labels[i],
            bottom=pre_bottom,
            linewidth=params['lines.linewidth'],
            edgecolor='black')
        pre_bottom += y

    ax.set_xticks(np.arange(n), xticks, rotation=0)
    ax.tick_params(axis='x', pad=5)
    max_value = np.max(Y)  # noqa: F841
    # ax.set_ylim(0, np.ceil(max_value))
    ax.set_ylim(0, ylim)
    # ax.plot(list(range(0,n,1)), [50] * (n))
    # ax.set_xlim(-0.5, 2.5)
    # ax.set_xlim(-0.5, 1.5)
    # print(ax.get_xlim())
    # exit(0)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax)
    ax.hlines(y=50,
              xmin=xmin,
              xmax=xmax,
              colors='gray',
              linestyles='--',
              label='_nolegend_')

    # ax.bar(ax.get_xlim()[0], 80, color='red')

    plt.legend(labels,
               ncol=my_params['ncol'],
               bbox_to_anchor=my_params['anchor'],
               columnspacing=my_params['columnspacing'],
               labelspacing=my_params['labelspacing'],
               handletextpad=my_params['handletextpad'],
               handleheight=my_params['handleheight'],
               handlelength=my_params['handlelength'])

    plt.xlabel(xlabel, labelpad=2)
    plt.ylabel(ylabel, labelpad=2)

    # axes = plt.gca()
    ax.spines[['right', 'top']].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines['bottom'].set_linewidth(params['lines.linewidth'])
    ax.spines['left'].set_linewidth(params['lines.linewidth'])
    ax.spines['right'].set_linewidth(params['lines.linewidth'])
    ax.spines['top'].set_linewidth(params['lines.linewidth'])

    figpath = 'plot.pdf' if not figpath else figpath
    plt.savefig(figpath,
                dpi=1000,
                bbox_inches='tight',
                pad_inches=0,
                format='pdf')
    print(figpath, 'is plot.')
    plt.close()


if __name__ == '__main__':

    params = {
        'axes.labelsize': '11',
        'xtick.labelsize': '11',
        'ytick.labelsize': '11',
        'lines.linewidth': 1,
        'legend.fontsize': '10',
        'figure.figsize': '4, 2',
        'legend.loc': 'upper center',  #[]"upper right", "upper left"]
        'legend.frameon': False,
        'font.family': 'Arial',
        'font.serif': 'Arial',
    }

    my_params = {
        'ncol': 2,  # 图例列数
        'anchor': (0.5, 1.22),  # 图例位置
        'columnspacing': 1.5,  # 横向图例间距
        'labelspacing': 0.5,  # 纵向图例间距
        'handletextpad': 0.2,  # 文字距离
        'handleheight': 0.7,  # 图例高度
        'handlelength': 1.2,  # 图例宽度
        'bar_width': 0.25,
        'colors': ['C0', 'C1', 'C2'],
        'hatchs': ['xx', '..', '**', '++'],
        # 'fontsize': 11,
    }

    labels = ['Retrieval', 'Generation']

    xlabel = 'Dataset'
    # ylabel = 'Norm. Execute Time (%)'
    ylabel = 'Time (s)'

    # 定义参数
    limit_values = [5, 10]
    entnum_values = [10, 20]
    datasets = ["rgb", "multihop"]
    xticks = ['RGB', 'Multihop']
    models = ["llama3.1_70b", "llama3.1_8b"]

    for model in models:
        for limit in limit_values:
            for entnum in entnum_values:
                times = []
                suffix = f'_limit{limit}_ent{entnum}_{model}'
                for dataset in datasets:
                    log_file = generate_log_filename(dataset, limit, entnum,
                                                     model)
                    # print(log_file)
                    assert file_exist(log_file)

                    retrieve, generate = parse_time(file_path=log_file)
                    times.append([retrieve, generate])

                    print(
                        f'{dataset}{suffix}: retrieve {retrieve:.3f} generate {generate:.3f}'
                    )

                times_np = np.stack(times, axis=1)
                # print(times)
                # print(times_np)

                if model == 'llama3.1_70b':
                    ylim = 10
                else:
                    ylim = 3

                plot_stack_bar(params,
                               my_params,
                               times_np,
                               labels,
                               xlabel,
                               ylabel,
                               ylim,
                               xticks,
                               figpath=f'./pdf/breakdown{suffix}.pdf')
                print()
