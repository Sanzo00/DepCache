import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np


def generate_cost(
    plot_params, my_params, Y, labels, xlabel, ylabel, xticks, ylims, figpath=None
):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    width = my_params["bar_width"]
    colors = my_params["colors"]
    hatchs = my_params["hatchs"]

    # fig, ax = plt.subplots()

    h_legs, e_legs = [], []

    def one_ax(ax, Y, xlabel, ylabel, xticks, ylims):
        n = len(Y[0])
        m = len(labels)
        ind = np.arange(n)
        offset = np.arange(m) - m // 2 + 0
        print(xticks)

        ax.set_xticks(np.arange(n), xticks, rotation=0)
        #   ax.set_yticks()
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.set_ylim(*ylims)

        #   ax.xlabel(xlabel, labelpad=2)
        #   ax.set_title(f'{xlabel}',x=0.5,y=-.3, fontsize=14)

        #   for i, y in enumerate(Y):
        #     print(i, y)
        #     ax.bar(i,y,width,color=colors[i], hatch=hatchs[i], label=labels[i] ,edgecolor='black', lw=my_params['bar_line'])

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

    # ax.set_xticks(np.arange(n), xticks, rotation=0)
    # ax.tick_params(axis='x', pad=5)
    # ax.set_ylim(*ylim)

    for i in range(len(Y)):
        num = f"1{len(Y)}{i+1}"
        print(num)
        ax = plt.subplot(int(num))
        one_ax(ax, Y[i], xlabel[i], ylabel[i], xticks, ylims[i])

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

    # plt.xlabel(xlabel, labelpad=2)
    # plt.ylabel(ylabel, labelpad=2)

    # axes = plt.gca()

    plt.subplots_adjust(wspace=0.25, hspace=0)  # 调整子图间距

    ax.spines[["right", "top"]].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines["bottom"].set_linewidth(params["lines.linewidth"])
    ax.spines["left"].set_linewidth(params["lines.linewidth"])
    ax.spines["right"].set_linewidth(params["lines.linewidth"])
    ax.spines["top"].set_linewidth(params["lines.linewidth"])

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
        "figure.figsize": "8, 2",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 3,  # 图例列数
        "anchor": (-0.18, 1.3),  # 图例位置
        "columnspacing": 2.5,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 1,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.2,
        "bar_line": 1.0,
        "colors": [
            "C2",
            "C1",
            "C0",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    Y = [
        # input lenght
        [
            [1, 1],  # norag
            [26.52, 24.72],  # graphrag llama3-8B
            [27.51, 24.73],  # graphrag qwen2.5-32B
        ],
        # TTFT
        [
            [1, 1],  # norag
            [6.544085544, 11.98748922],  # graphrag llama3-8B
            [8.275130246, 13.90805999],  # graphrag qwen2.5-32B
        ],
    ]

    labels = ["NoRAG", "GraphRAG (Llama3-8B)", r"GraphRAG (Qwen2.5-32B)"]
    xticks = ["RGB", "MultiHop"]
    #   xlabels = ['(a)', '(b)']
    xlabels = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    ylabels = ["Norm. Input Length", "Norm. TTFT"]
    ylims = [(0, 30), (0, 15)]

    generate_cost(
        params,
        my_params,
        Y,
        labels,
        xlabels,
        ylabels,
        xticks,
        ylims,
        figpath="motivation1_generate_cost.pdf",
    )
