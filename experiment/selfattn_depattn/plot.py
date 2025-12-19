import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np

from utils import create_dir


def plot(
    plot_params,
    my_params,
    Y,
    labels,
    xlabel,
    ylabel,
    xticks,
    yticks,
    ylims,
    xlim,
    figpath=None,
):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    width = my_params["bar_width"]
    colors = my_params["colors"]
    hatchs = my_params["hatchs"]

    # fig, ax = plt.subplots()

    h_legs, e_legs = [], []

    def one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims):
        n = len(Y[0])
        m = len(labels)
        ind = np.arange(n)
        offset = np.arange(m) - (m - 1) / 2 + 0

        ax.set_xticks(np.arange(n), xticks, rotation=0)
        yticks_str = [f"{x:.1f}" for x in yticks]
        ax.set_yticks(yticks, yticks_str, rotation=0)
        #   ax.set_yticks()
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.set_ylim(*ylims)
        ax.set_xlim(*xlim)

        for i, y in enumerate(Y):
            leg1 = plt.bar(
                ind + (offset[i] * width),
                y,
                width,
                color=colors[i],
                hatch=hatchs[i],
                label=labels[i],
                edgecolor="white",
            )
            leg2 = plt.bar(
                ind + (offset[i] * width),
                y,
                width,
                color="none",
                lw=my_params["bar_line"],
                edgecolor="black",
            )
            h_legs.append(leg1)
            e_legs.append(leg2)

    h_legs = h_legs[: len(labels)]
    e_legs = e_legs[: len(labels)]

    ax = plt.subplot(111)
    one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims)

    legs = [(x, y) for x, y in zip(h_legs, e_legs)]
    plt.legend(
        legs,
        labels,
        ncol=my_params["ncol"],
        bbox_to_anchor=my_params["anchor"],
        columnspacing=my_params["columnspacing"],
        labelspacing=my_params["labelspacing"],
        handletextpad=my_params["handletextpad"],
        handleheight=my_params["handleheight"],
        handlelength=my_params["handlelength"],
    )

    plt.subplots_adjust(wspace=0.25, hspace=0)  # 调整子图间距

    ax.spines[["right", "top"]].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines["bottom"].set_linewidth(params["lines.linewidth"])
    ax.spines["left"].set_linewidth(params["lines.linewidth"])
    ax.spines["right"].set_linewidth(params["lines.linewidth"])
    ax.spines["top"].set_linewidth(params["lines.linewidth"])
    # ax.grid(visible=True,axis="y")

    figpath = "plot.pdf" if not figpath else figpath
    plt.savefig(figpath, dpi=1000, bbox_inches="tight", pad_inches=0.02, format="pdf")
    print(figpath, "is plot.")
    plt.close()


if __name__ == "__main__":

    params = {
        "axes.labelsize": "11",
        "xtick.labelsize": "11",
        "ytick.labelsize": "11",
        "lines.linewidth": 1,
        "legend.fontsize": "11",
        # "figure.figsize": "4, 2.3",
        "figure.figsize": "4, 1.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 2,  # 图例列数
        "anchor": (0.505, 1.38),  # 图例位置
        "columnspacing": 2,  # 横向图例间距
        "labelspacing": 0.1,  # 纵向图例间距
        "handletextpad": 0.3,  # 文字距离
        "handleheight": 0.6,  # 图例高度
        "handlelength": 1.1,  # 图例宽度
        "bar_width": 0.25,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            # "#6baed6",
            "C2",
            "C3",
            # "#fdae6b",
            # "#ffbb78"
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    data_config = {
        "Qwen2.5-32B_RGB_ylim": (0, 4),
        "Qwen2.5-32B_RGB_yticks": np.linspace(*(0, 4), num=5),
        "Qwen2.5-32B_MultiHop_ylim": (0, 4),
        "Qwen2.5-32B_MultiHop_yticks": np.linspace(*(0, 4), num=5),
    }

    model_list = ["Llama3-8B", "Qwen2.5-32B"]
    dataset_list = ["RGB", "MultiHop"]

    xticks = ["1k", "2k", "3k", "4k", "5k", "6k", "7k", "8k"]
    token_lengths = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]

    ylabel = "TTFT (s)"
    # xlabel = "Input Prompt Length"
    xlabel = "Prompt Length"
    xlim = (-0.5, 7.5)

    create_dir("./pdf/TTFT_all")

    all_Y = [
        # RGB Qwen 32b
        [
            # selfattn_wocache
            [0.58, 0.915, 1.31, 1.76, 2.22, 2.7, 3.07, 3.63],
            # speedup: selfattn_wocache / depattn_wocache
            [1.11, 1.15, 1.29, 1.31, 1.36, 1.37, 1.4, 1.37],
            # speedup: selfattn_wocache / depattn_cache
            [1.61, 1.69, 1.71, 1.73, 1.77, 1.79, 1.77, 1.76],  #
        ],
        # Multihop Qwen 32b
        [
            # selfattn_wocache
            [0.60, 0.89, 1.46, 1.63, 2.3, 2.7, 3.15, 3.6],
            # speedup: selfattn_wocache / depattn_wocache
            [1.14, 1.26, 1.37, 1.18, 1.45, 1.65, 1.66, 1.61],
            # speedup: selfattn_wocache / depattn_cache
            [2.31, 2.57, 3.01, 2.85, 3.23, 3.38, 3.45, 3.49],  #
        ],
    ]

    for Y, dataset in zip(all_Y, ["RGB", "MultiHop"]):

        Y = np.array(Y)
        Y[1] = Y[0] / Y[1]
        Y[2] = Y[0] / Y[2]

        labels = [
            "SelfAttn",
            "DepAttn",
            # "SelfAttn (with kv cache)",
            "DepAttn (w/ KV cache)",
        ]

        figpath = f"./pdf/TTFT_all/Qwen2.5-32B_{dataset}.pdf"
        plot(
            params,
            my_params,
            Y,
            labels,
            xlabel,
            ylabel,
            xticks,
            yticks=data_config[f"Qwen2.5-32B_{dataset}_yticks"],
            ylims=data_config[f"Qwen2.5-32B_{dataset}_ylim"],
            xlim=xlim,
            figpath=figpath,
        )
        print()
