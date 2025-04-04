import json

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np

from utils import create_dir, file_exist


def parse_result(path):
    assert file_exist(path), path
    result_data = []
    with open(path, "r") as f:
        for line in f:
            result_data.append(json.loads(line.strip()))
    throughput = [item["metrics"]["throughput"] for item in result_data]
    avg_ttft = [item["metrics"]["ttft_mean"] for item in result_data]
    mid_ttft = [item["metrics"]["ttft_median"] for item in result_data]
    cache_hit_rate = [item["metrics"]["cache_hit_rate"] for item in result_data]
    req_rate = [item["config"]["request_rate"] for item in result_data]
    return throughput, avg_ttft, mid_ttft, cache_hit_rate, req_rate


def plot_line(
    plot_params,
    my_params,
    X,
    Y,
    labels,
    xlabel,
    ylabel,
    xticks,
    yticks,
    xlim,
    ylim,
    figpath,
):
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    mark_size = my_params["mark_size"]

    # fmt: off
    markers = [
        'o', 'v', 'v', 'p', '*', 'd', 'X', 'D', 'o', 's', 'v', 'p', '*', 'd',
        'X', 'D'
    ]
    # marker_every = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    colors = [
        'C0', 'C1', 'C2', 'C3', 'C4', 'C5',
    ]
    # fmt: on

    ax1 = plt.subplot(111)
    # plt.grid(axis="y", alpha=0.5)

    for i, (x, y, label) in enumerate(zip(X, Y, labels)):
        ax1.plot(
            x, y, label=label, color=colors[i], marker=markers[i], markersize=mark_size
        )

    ax1.set_yticks(yticks)
    ax1.set_xticks(xticks)
    ax1.set_ylim(ylim)
    ax1.set_xlim(xlim)

    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)

    plt.legend(
        # legs,
        # labels,
        ncol=my_params["ncol"],
        bbox_to_anchor=my_params["anchor"],
        columnspacing=my_params["columnspacing"],
        labelspacing=my_params["labelspacing"],
        handletextpad=my_params["handletextpad"],
        handleheight=my_params["handleheight"],
        handlelength=my_params["handlelength"],
    )

    plt.savefig(
        figpath, dpi=1000, bbox_inches="tight", pad_inches=0, format="pdf"
    )  # bbox_inches='tight'会裁掉多余的白边
    print(figpath, "is plot.")
    plt.close()


def plot_line_all(
    plot_params,
    my_params,
    X,
    Y,
    labels,
    xlabel,
    ylabel,
    xticks,
    yticks,
    xlims,
    ylims,
    figpath,
):
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    mark_size = my_params["mark_size"]

    # fmt: off
    markers = [
        'o', 'v', 'v', 'p', '*', 'd', 'X', 'D', 'o', 's', 'v', 'p', '*', 'd',
        'X', 'D'
    ]
    # marker_every = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    colors = [
        'C0', 'C1', 'C2', 'C3', 'C4', 'C5',
    ]
    # fmt: on
    # plt.grid(axis="y", alpha=0.5)

    def one_ax(ax, X, Y, xtick, ytick, xlim, ylim, xlabel="", ylabel="", labels=None):
        for i, (x, y) in enumerate(zip(X, Y)):

            label = labels[i] if labels else None
            ax.plot(
                x,
                y,
                label=label,
                color=colors[i],
                marker=markers[i],
                markersize=mark_size,
            )

        ax.set_yticks(ytick)
        ax.set_xticks(xtick)
        ax.set_ylim(ylim)
        ax.set_xlim(xlim)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        if labels:

            plt.legend(
                # legs,
                # labels,
                ncol=my_params["ncol"],
                bbox_to_anchor=my_params["anchor"],
                columnspacing=my_params["columnspacing"],
                labelspacing=my_params["labelspacing"],
                handletextpad=my_params["handletextpad"],
                handleheight=my_params["handleheight"],
                handlelength=my_params["handlelength"],
            )

    for i, (x, y, xtick, ytick, xlim, ylim) in enumerate(
        zip(X, Y, xticks, yticks, xlims, ylims)
    ):
        ax = plt.subplot(3, 4, i + 1)
        # ax_xlabel = xlabel if i == 9 else ""
        ax_xlabel = ""
        ax_ylabel = ylabel if i in [0, 4, 8] else ""
        ax_labels = labels if i == 0 else None

        one_ax(
            ax,
            x,
            y,
            xtick,
            ytick,
            xlim,
            ylim,
            xlabel=ax_xlabel,
            ylabel=ax_ylabel,
            labels=ax_labels,
        )

    # plt.text(*my_params_all['xlabel_loc'], xlabel, fontsize=plot_params['axes.labelsize'],transform=ax.transAxes)
    plt.text(
        *my_params_all["xlabel_loc"], xlabel, fontsize=plot_params["axes.labelsize"]
    )

    plt.text(
        *my_params_all["llama_loc"], "Llama3-8B", fontsize=plot_params["axes.labelsize"]
    )
    plt.text(
        *my_params_all["mistral_loc"],
        "Mistral-7B",
        fontsize=plot_params["axes.labelsize"],
    )
    plt.text(
        *my_params_all["qween14_loc"],
        "Qwen2.5-14B",
        fontsize=plot_params["axes.labelsize"],
    )
    plt.text(
        *my_params_all["qwen32_loc"],
        "Qwen2.5-32B",
        fontsize=plot_params["axes.labelsize"],
    )

    plt.text(
        *my_params_all["rgb_loc"],
        "RGB\nDataset",
        fontsize=plot_params["axes.labelsize"],
    )
    plt.text(
        *my_params_all["multi_loc"],
        "MultiHop\nDataset",
        fontsize=plot_params["axes.labelsize"],
    )
    plt.text(
        *my_params_all["dragon_loc"],
        "DragonBall\nDataset",
        fontsize=plot_params["axes.labelsize"],
    )

    # ax.text(0.5, 0.9, "Title", transform=ax.transAxes, fontsize=14)

    plt.subplots_adjust(hspace=my_params["hspace"], wspace=my_params["wspace"])

    plt.savefig(
        figpath, dpi=1000, bbox_inches="tight", pad_inches=0, format="pdf"
    )  # bbox_inches='tight'会裁掉多余的白边
    print(figpath, "is plot.")
    plt.close()


def longest_increasing_subsequence(X, Y):
    n = len(X)
    dp = [1] * n
    predecessor = [-1] * n

    for i in range(1, n):
        for j in range(i):
            if X[i] > X[j] and Y[i] > Y[j]:
                if dp[i] < dp[j] + 1:
                    dp[i] = dp[j] + 1
                    predecessor[i] = j

    max_length = max(dp)
    index = dp.index(max_length)

    subsequence = []
    while index != -1:
        subsequence.append(X[index])
        index = predecessor[index]

    subsequence.reverse()
    return subsequence


# fmt: off
req_rates = {
    "rgb_llama3_depattn": [0.3,  0.9,  1.5, 2.1, 2.7, 3.6,  4.5, 7.5, 14.1,  19.2],
    "rgb_llama3_selfattn": [0.3, 0.9, 1.2, 1.8, 2.1, 2.4, 2.7, 3.3, 4.5, 5.4, 8.1, 8.4, 10.5, 11.1,  19.5],
    "rgb_llama3_selfattn_vllm": [0.3, 0.9, 1.2, 1.8, 2.1, 2.4, 2.7, 3.3, 8.1, 11.1, 19.5],

    "rgb_mistral_depattn": [0.3, 0.6, 0.9, 1.2, 1.8, 2.1, 2.4, 4.8, 9.6, 19.8],
    "rgb_mistral_selfattn": [0.3, 0.6, 0.9, 1.2, 1.8, 2.4, 5.1, 9.6, 18.9],
    "rgb_mistral_selfattn_vllm": [0.3, 0.6, 0.9, 1.2, 1.8, 2.4, 5.1, 18.9],

    'rgb_qwen_14b_depattn': [0.3, 0.9, 1.5, 2.1, 3.6, 14.1],
    'rgb_qwen_14b_selfattn': [0.3, 0.4, 0.8, 1.0, 1.2, 1.8, 2.7, 5.4, 8.1, 11.1, 19.5],
    'rgb_qwen_14b_selfattn_vllm': [0.3, 0.4, 0.8, 1.0, 1.2, 1.8, 2.7, 5.4, 19.5],

    'rgb_qwen_32b_depattn': [0.3,0.5, 0.7, 0.9, 1.1, 1.5, 2.7, 4.5],
    'rgb_qwen_32b_selfattn': [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.1, 19.5],
    'rgb_qwen_32b_selfattn_vllm': [0.3, 0.4, 0.5, 0.8, 1.1, 19.5],


    'multihop_llama3_depattn': [0.3,  1.8, 3.3,  5.4, 7.2, 9.9,  16.2],
    'multihop_llama3_selfattn': [0.3, 1.5, 2.4, 3.3, 4.2, 5.7, 6.0, 6.6, 9.6],
    'multihop_llama3_selfattn_vllm': [0.3, 1.5, 2.4, 3.3, 4.2, 6.6, 9.6],

    'multihop_mistral_depattn': [0.3, 1.8,  3.3,  5.7,  7.2,  12.6, 18.3],
    'multihop_mistral_selfattn': [0.3, 1.5, 2.7, 3.0, 3.9,  6.3,  8.4,  18.9],
    'multihop_mistral_selfattn_vllm': [0.3, 1.5, 2.7, 3.0, 3.9, 6.3, 8.4, 18.9],

    'multihop_qwen_14b_depattn': [0.3, 1.8, 3.3, 5.4, 7.2, 7.8, 8.7],
    'multihop_qwen_14b_selfattn': [0.3, 0.9, 1.8, 2.1, 2.4, 2.7, 6.0],
    'multihop_qwen_14b_selfattn_vllm': [0.3, 0.9, 1.8, 2.4, 6.0],

    'multihop_qwen_32b_depattn':  [0.3, 0.6, 1.2, 1.5, 1.8, 2.1, 2.4, 3.0, 5.0,  8.7],
    'multihop_qwen_32b_selfattn': [0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 3.1, 5.7, 6.0],
    'multihop_qwen_32b_selfattn_vllm': [0.3, 0.6, 0.9, 1.2, 3.1, 5.7],


    'dragonball_llama3_depattn': [0.3, 1.8, 3.3, 4.2, 5.1, 5.4, 16.2],
    'dragonball_llama3_selfattn': [0.3, 0.9,1.5, 2.4, 2.8, 3.3, 4.2, 5.7, 6.0],
    'dragonball_llama3_selfattn_vllm': [0.3, 0.9, 1.5, 2.4, 2.8, 3.3, 4.2, 5.7, 6.0],

    'dragonball_mistral_depattn': [0.3, 2.0, 3.0, 3.3, 4.5, 5.0, 7.2],
    'dragonball_mistral_selfattn': [0.3, 0.9, 1.2, 1.5, 1.8, 2.4, 2.7, 3.0, 6.3, 8.4, 18.9],
    'dragonball_mistral_selfattn_vllm': [0.3, 0.9, 1.2, 1.5, 1.8, 2.4, 2.7, 3.0, 6.3, 8.4, 18.9],

    'dragonball_qwen_14b_depattn': [0.3, 0.6, 1.2, 2.3, 2.8, 6.0, 7.8],
    'dragonball_qwen_14b_selfattn': [0.3, 0.6, 0.9, 1.2, 1.8, 2.1, 2.4, 4.0, 6.0, 5.5],
    'dragonball_qwen_14b_selfattn_vllm': [0.3, 0.6, 0.9, 2.1, 2.4, 4.0, 6.0],

    'dragonball_qwen_32b_depattn': [0.3, 0.6, 1.2, 1.5, 1.8, 6.0, 8.7],
    'dragonball_qwen_32b_selfattn': [0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 2.7, 3.3, 4.1, 3.9, 5.7],
    'dragonball_qwen_32b_selfattn_vllm': [0.3, 0.6, 1.2, 1.5, 2.1, 2.7, 3.3, 3.9, 4.1],
}

plot_config = {
    "rgb_llama3_xlim": (0, 3.4),
    "rgb_llama3_xtick": np.linspace(0, 3, 4),
    "rgb_llama3_ylim": (0, 3),
    "rgb_llama3_ytick": np.linspace(0, 3, 4),

    "rgb_mistral_xlim": (0, 2.5),
    "rgb_mistral_ylim": (0, 3),
    "rgb_mistral_xtick": np.linspace(0, 2, 3),
    "rgb_mistral_ytick": np.linspace(0, 3, 4),

    "rgb_qwen_14b_xlim": (0, 2.1),
    "rgb_qwen_14b_xtick": np.linspace(0, 2, 3),
    "rgb_qwen_14b_ylim": (0, 3),
    "rgb_qwen_14b_ytick": np.linspace(0, 3, 4),

    "rgb_qwen_32b_xlim": (0, 1.2),
    "rgb_qwen_32b_xtick": np.linspace(0, 1, 3),
    "rgb_qwen_32b_ylim": (0, 5),
    "rgb_qwen_32b_ytick": np.linspace(0, 4, 3),

    #############################################
    "multihop_llama3_xlim": (0, 8),
    "multihop_llama3_ylim": (0, 3),
    "multihop_llama3_xtick": np.linspace(0, 8, 5),
    "multihop_llama3_ytick": np.linspace(0, 3, 4),

    "multihop_mistral_xlim": (0, 8),
    "multihop_mistral_ylim": (0, 3),
    "multihop_mistral_xtick": np.linspace(0, 8, 5),
    "multihop_mistral_ytick": np.linspace(0, 3, 4),

    "multihop_qwen_14b_xlim": (0, 5),
    "multihop_qwen_14b_ylim": (0, 4),
    "multihop_qwen_14b_xtick": np.linspace(0, 5, 3),
    "multihop_qwen_14b_ytick": np.linspace(0, 4, 3),

    "multihop_qwen_32b_xlim": (0, 3),
    "multihop_qwen_32b_ylim": (0, 4),
    "multihop_qwen_32b_xtick": np.linspace(0, 3, 4),
    "multihop_qwen_32b_ytick": np.linspace(0, 4, 3),

    #############################################
    "dragonball_llama3_xlim": (0, 6),
    "dragonball_llama3_xtick": np.linspace(0, 6, 4),
    "dragonball_llama3_ylim": (0, 3.2),
    "dragonball_llama3_ytick": np.linspace(0, 3, 4),

    # "dragonball_llama3_xlim": (0, 6),
    # "dragonball_llama3_xtick": np.linspace(0, 6, 4),
    # "dragonball_llama3_ylim": (0, 2),
    # "dragonball_llama3_ytick": np.linspace(0, 2, 3),

    "dragonball_mistral_xlim": (0, 6),
    "dragonball_mistral_xtick": np.linspace(0, 6, 4),
    "dragonball_mistral_ylim": (0, 3),
    "dragonball_mistral_ytick": np.linspace(0, 3, 4),

    "dragonball_qwen_14b_xlim": (0, 3),
    "dragonball_qwen_14b_ylim": (0, 3),
    "dragonball_qwen_14b_xtick": np.linspace(0, 3, 4),
    "dragonball_qwen_14b_ytick": np.linspace(0, 3, 4),

    "dragonball_qwen_32b_xlim": (0, 2),
    "dragonball_qwen_32b_ylim": (0, 4),
    "dragonball_qwen_32b_xtick": np.linspace(0, 2, 3),
    "dragonball_qwen_32b_ytick": np.linspace(0, 4, 3),
}
# fmt: on


params = {
    "axes.labelsize": "11",
    "xtick.labelsize": "11",
    "ytick.labelsize": "11",
    "lines.linewidth": 1.5,
    "legend.fontsize": "11",
    "figure.figsize": "4, 2",
    "legend.loc": "upper center",  # []"upper right", "upper left"]
    "legend.frameon": False,
    "font.family": "Arial",
    "font.serif": "Arial",
}

my_params = {
    "ncol": 3,  # 图例列数
    "anchor": (0.48, 1.3),  # 图例位置
    "columnspacing": 2.5,  # 横向图例间距
    "labelspacing": 1.5,  # 纵向图例间距
    "handletextpad": 0.5,  # 文字距离
    "handleheight": 1,  # 图例高度
    "handlelength": 1.5,  # 图例宽度
    "mark_size": 4,
    "bar_width": 0.2,
    "bar_line": 1.0,
    "colors": [
        "C2",
        "C1",
        "C0",
    ],
    "hatchs": ["xx", "..", "**", "++"],
}


params_all = {
    "axes.labelsize": "11",
    "xtick.labelsize": "11",
    "ytick.labelsize": "11",
    "lines.linewidth": 1.5,
    "legend.fontsize": "11",
    "figure.figsize": "11.2, 4.5",
    "legend.loc": "upper center",  # []"upper right", "upper left"]
    "legend.frameon": False,
    "font.family": "Arial",
    "font.serif": "Arial",
}
my_params_all = {
    "ncol": 3,  # 图例列数
    "anchor": (2.2, 1.7),  # 图例位置
    # "xlabel_loc": (-4.5, -2),
    "xlabel_loc": (-3.5, -2),
    "llama_loc": (-7, 15),
    "mistral_loc": (-4.5, 15),
    "qween14_loc": (-2, 15),
    "qwen32_loc": (0.5, 15),
    "rgb_loc": (-8.9, 12),
    "multi_loc": (-8.9, 6.5),
    "dragon_loc": (-8.9, 1.5),
    "hspace": 0.3,
    "wspace": 0.25,
    "columnspacing": 10,  # 横向图例间距
    "labelspacing": 1.5,  # 纵向图例间距
    "handletextpad": 1,  # 文字距离
    "handleheight": 1,  # 图例高度
    "handlelength": 2,  # 图例宽度
    "ylabel_loc": (2.5, 1.5),
    "mark_size": 4,
    "bar_width": 0.2,
    "bar_line": 1.0,
    "colors": [
        "C2",
        "C1",
        "C0",
    ],
    "hatchs": ["xx", "..", "**", "++"],
}

create_dir("./pdf")


datasets = [
    "rgb_llama3",
    "rgb_mistral",
    "rgb_qwen_14b",
    "rgb_qwen_32b",
    "multihop_llama3",
    "multihop_mistral",
    "multihop_qwen_14b",
    "multihop_qwen_32b",
    "dragonball_llama3",
    "dragonball_mistral",
    "dragonball_qwen_14b",
    "dragonball_qwen_32b",
]

all_X, all_Y = [], []
all_xlim, all_ylim = [], []
all_xtick, all_ytick = [], []

for dataset in datasets:
    # for dist in ["poisson", "uniform"]:
    for dist in ["uniform"]:

        X_throuthput = []
        Y_ttft = []
        all_ttft = []
        all_throughput = []
        all_ttft_long_inc = []
        all_throughput_long_inc = []
        all_ttft_select = []
        all_throughput_select = []
        for attn in ["selfattn", "depattn"]:
            for backend in ["vllm", "sglang"]:
                if backend == "vllm":
                    if attn == "selfattn":
                        result_file = f"./result/{dataset}_{dist}_{attn}_{backend}.log"
                        target_rate = req_rates[f"{dataset}_{attn}_{backend}"]
                    else:
                        continue
                else:
                    result_file = f"./result/{dataset}_{dist}_{attn}.log"
                    target_rate = req_rates[f"{dataset}_{attn}"]

                throughput, avg_ttft, mid_ttft, cache_hit_rate, req_rate = parse_result(
                    result_file
                )

                throughput_ttft = {}

                for p, x, y in zip(req_rate, throughput, avg_ttft):
                    p = round(p, 1)
                    # print(p, x, y)
                    if p not in throughput_ttft:
                        throughput_ttft[p] = []
                    throughput_ttft[p].append((x, y))

                num_item = len(req_rate) // len(throughput_ttft)

                for k, v in throughput_ttft.items():
                    data = np.average(np.array(v), axis=0)
                    throughput_ttft[k] = list(data)

                # for k,v in throughput_ttft.items():
                #     print(f"req_rate: {k} avg_throughput {v[0]} avg_ttft {v[1]}")

                sorted_throughput_ttft = dict(
                    sorted(throughput_ttft.items(), key=lambda item: item[1][0])
                )

                # for k,v in sorted_throughput_ttft.items():
                #     print(f"req_rate: {k} avg_throughput {v[0]} avg_ttft {v[1]}")

                #############################################
                #  first prcess step1, then update the `req_rates` and run step2

                ############# step1. select by long inc seq
                throughput = [v[0] for v in sorted_throughput_ttft.values()]
                # for i in range(1, len(throughput)):
                #     assert throughput[i] > throughput[i-1]
                avg_ttft = [v[1] for v in sorted_throughput_ttft.values()]
                all_ttft.append(avg_ttft)
                all_throughput.append(throughput)

                throughput = longest_increasing_subsequence(throughput, avg_ttft)
                avg_ttft = [
                    v[1] for v in sorted_throughput_ttft.values() if v[0] in throughput
                ]

                for i in range(1, len(avg_ttft)):
                    assert avg_ttft[i] >= avg_ttft[i - 1]

                all_ttft_long_inc.append(avg_ttft)
                all_throughput_long_inc.append(throughput)

                assert len(throughput) == len(avg_ttft)
                # select_rate = [k for k,v in sorted_throughput_ttft.items() if v[0] in throughput]
                # print(select_rate)

                throughput_rate = {v[0]: k for k, v in sorted_throughput_ttft.items()}
                # print("throughput_rate:",throughput_rate)
                select_rate = [throughput_rate[k] for k in throughput]
                # if backend == "vllm":
                #     print(f"'{dataset}_{attn}_{backend}': {select_rate},\n")
                # else:
                #     print(f"'{dataset}_{attn}': {select_rate},\n")
                #################

                throughput = []
                avg_ttft = []

                ################## step2 select by rate
                for rate, v in sorted_throughput_ttft.items():
                    if rate not in target_rate:
                        continue
                    throughput.append(v[0])
                    avg_ttft.append(v[1])
                #################
                #############################################

                sorted_data = sorted(zip(throughput, avg_ttft))
                sorted_throughput, sorted_avg_ttft = zip(*sorted_data)

                # print(f"{len(sorted_throughput)=} {len(sorted_avg_ttft)=}")
                # print(f"{sorted_throughput=}")
                # print(f"{sorted_avg_ttft=}")
                X_throuthput.append(sorted_throughput)
                Y_ttft.append(sorted_avg_ttft)

                all_ttft_select.append(sorted_avg_ttft)
                all_throughput_select.append(sorted_throughput)

        def compute_throughput_speedup(TTFT, Throughput, ttft_ratio=5):

            first_ttft = [ttft[0] for ttft in TTFT]

            avg_ttft = np.average(first_ttft)

            # print("min ttft: ", first_ttft, "avg", avg_ttft)
            ttft_limit = avg_ttft * ttft_ratio

            high_th = []

            for ttft, throughput in zip(TTFT, Throughput):
                idx = np.searchsorted(ttft, ttft_limit, side="right")
                assert idx > 0
                # print('ttft_limit', ttft_limit, 'idx', idx, 'ttft_target', ttft[idx-1], 'throughput', throughput[idx-1])
                high_th.append(throughput[idx - 1])

            # speedup = np.array(target_throughput) / target_throughput[0]

            # print(f"{speedup=}")

            return f"{high_th[2] / high_th[0]:.2f}", f"{high_th[2] / high_th[1]:.2f}"

            # for ttft, throughput in zip(TTFT, Throughput):

        ####### compute throughput speedup
        # speedup = compute_throughput_speedup(all_ttft, all_throughput, ttft_ratio=5)
        # print(f"{dataset}(all_throughput) speedup: vllm {speedup[0]}, sglang: {speedup[1]}")

        # speedup = compute_throughput_speedup(all_ttft_long_inc, all_throughput_long_inc, ttft_ratio=5)
        # print(f"{dataset}(all_throughput_long_inc) speedup: vllm {speedup[0]}, sglang: {speedup[1]}")

        speedup = compute_throughput_speedup(
            all_ttft_select, all_throughput_select, ttft_ratio=5
        )
        print(
            f"{dataset}(all_throughput_select) speedup: vllm {speedup[0]}, sglang: {speedup[1]}"
        )

        all_X.append(X_throuthput)
        all_Y.append(Y_ttft)
        all_xlim.append(plot_config[f"{dataset}_xlim"])
        all_ylim.append(plot_config[f"{dataset}_ylim"])
        all_xtick.append(plot_config[f"{dataset}_xtick"])
        all_ytick.append(plot_config[f"{dataset}_ytick"])

        plot_line(
            X=X_throuthput,
            Y=Y_ttft,
            labels=["vLLM", "SGLang", "DepCache (ours)"],
            xlabel="Request Rate (req/s)",
            ylabel="TTFT (s)",
            ylim=plot_config[f"{dataset}_ylim"],
            xlim=plot_config[f"{dataset}_xlim"],
            xticks=plot_config[f"{dataset}_xtick"],
            yticks=plot_config[f"{dataset}_ytick"],
            figpath=f"./pdf/{dataset}_{dist}.pdf",
            plot_params=params,
            my_params=my_params,
        )


plot_line_all(
    X=all_X,
    Y=all_Y,
    labels=["vLLM", "SGLang", "DepCache (ours)"],
    xlabel="Request Rate (req/s)",
    ylabel="TTFT (s)",
    ylims=all_ylim,
    xlims=all_xlim,
    xticks=all_xtick,
    yticks=all_ytick,
    figpath=f"./pdf/throughput_ttft.pdf",
    plot_params=params_all,
    my_params=my_params_all,
)
