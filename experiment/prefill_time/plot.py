import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab
from utils.base import read_json


def plot_stack_bar(plot_params,
                   my_params,
                   Y,
                   labels,
                   xlabel,
                   ylabel,
                   xticks=None,
                   figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    colors = my_params['colors']
    # hatchs = my_params['hatchs']

    # fig,
    fig, ax = plt.subplots()

    # n = Y.shape[1]
    ind = Y[0]
    pre_bottom = np.zeros(len(Y[0]))
    for i, y in enumerate(Y[1:]):
        plt.bar(ind,
                y,
                width,
                color=colors[i],
                label=labels[i],
                bottom=pre_bottom,
                linewidth=params['lines.linewidth'],
                edgecolor=colors[i])
        pre_bottom += y

    # plt.xticks(np.arange(n), xticks, rotation=0)

    # ax.set_xticks(np.arange(n), xticks, rotation=0)
    print(xticks)
    ax.set_xticks(xticks, [f'{x//1024}k' if x > 0 else '0' for x in xticks],
                  rotation=0)
    ax.tick_params(axis='x', pad=5)
    max_y = max(np.sum(Y[1:, :], axis=0))
    ax.set_ylim(0, 1200)
    ax.set_ylim(0, np.ceil(max_y))

    ax.set_xlim(0, 4096)
    # ax.grid(True, axis='y')

    plt.legend(labels,
               ncol=my_params['ncol'],
               bbox_to_anchor=my_params['anchor'],
               columnspacing=my_params['columnspacing'],
               labelspacing=my_params['labelspacing'],
               handletextpad=my_params['handletextpad'],
               handleheight=my_params['handleheight'],
               handlelength=my_params['handlelength'])

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # axes = plt.gca()
    ax.spines[['right', 'top']].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines['bottom'].set_linewidth(params['lines.linewidth'])
    ax.spines['left'].set_linewidth(params['lines.linewidth'])
    ax.spines['right'].set_linewidth(params['lines.linewidth'])
    ax.spines['top'].set_linewidth(params['lines.linewidth'])

    if figpath:
        figpath = figpath.replace(':', '_')
    else:
        figpath = 'plot.pdf'
    plt.savefig(figpath,
                dpi=1000,
                bbox_inches='tight',
                pad_inches=0,
                format='pdf')
    print(figpath, 'is plot.')
    plt.close()


def normalized_Y(Y):
    col_sum = Y.sum(axis=0)
    Y = Y / col_sum[np.newaxis, :]
    return Y


if __name__ == '__main__':

    params = {
        'axes.labelsize': '11',
        'xtick.labelsize': '11',
        'ytick.labelsize': '11',
        'lines.linewidth': 1,
        'legend.fontsize': '11',
        'figure.figsize': '4, 2',
        'legend.loc': 'upper center',  #[]"upper right", "upper left"]
        'legend.frameon': False,
        'font.family': 'Arial',
        'font.serif': 'Arial',
    }

    my_params = {
        'ncol': 2,  # 图例列数
        'anchor': (0.5, 1.25),  # 图例位置
        'columnspacing': 2,  # 横向图例间距
        'labelspacing': 0.5,  # 纵向图例间距
        'handletextpad': 0.5,  # 文字距离
        'handleheight': 0.7,  # 图例高度
        'handlelength': 1.5,  # 图例宽度
        'bar_width': 5,
        'colors': [
            'C0',
            'C1',
            'C2',
            'C3',
        ],
        'hatchs': ['xx', '..', '**', '++'],
    }

    llm_model = 'llama2:13b'
    # llm_model = 'llama2:70b'
    data = read_json(f'./log/vllm_{llm_model}.txt')
    prompt_lens = [0] + data['prompt_len']
    decode_times = np.array([0] + data['decode_time']) * 1000
    prefill_times = np.array([0] + data['prefill_time']) * 1000

    # for i in range(100):
    #    decode_times[i] = 0

    # Fit a polynomial of degree 1
    poly_coefficients = np.polyfit(prompt_lens, prefill_times, 2)
    poly_fit = np.poly1d(poly_coefficients)
    prefill_times_smooth = poly_fit(prompt_lens)
    # print(prefill_times[:5])
    # print(prefill_times_smooth[:5])

    # Y1 = np.random.randint(0, 101, size=(4, 5))
    # Y2 = np.random.randint(0, 101, size=(4, 5))

    # Y1 = normalized_Y(Y1) * 100
    # Y2 = normalized_Y(Y2) * 100

    # print(Y1)
    inference_time = np.stack([prompt_lens, decode_times, prefill_times])
    inference_time = np.stack(
        [prompt_lens, decode_times, prefill_times_smooth])
    # inference_time = inference_time[:, :10]
    # print(inference_time[:, :5])
    # print(inference_time)

    labels = ['Decode phase', 'Prefill phase']
    xticks = list(range(0, 4097, 1024))
    xlabel = 'Prompt length (# tokens)'
    ylabel = 'Time (ms)'

    plot_stack_bar(params,
                   my_params,
                   inference_time,
                   labels,
                   xlabel,
                   ylabel,
                   xticks,
                   figpath=f'./pdf/inference_time_{llm_model}.pdf')
