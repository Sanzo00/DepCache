import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np


def generate_cost(
    plot_params,
    my_params,
    Y,
    labels,
    xlabel,
    ylabel,
    xticks,
    yticks,
    ylims,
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
        # print(offset)
        # print(xticks)

        ax.set_xticks(np.arange(n), xticks, rotation=0)
        yticks_str = [f"{x:.1f}" for x in yticks]
        ax.set_yticks(yticks, yticks_str, rotation=0)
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
        # "figure.figsize": "4, 2.5",
        "figure.figsize": "4, 1.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 3,  # 图例列数
        "anchor": (0.5, 1.3),  # 图例位置
        "columnspacing": 1.95,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.25,  # 文字距离
        "handleheight": 1,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.25,
        "bar_line": 1.0,
        "colors": [
            "C2",
            "C0",
            "C1",
        ],
        "hatchs": ["xx", "**", "..", "++"],
        # "hatchs": ["xx", "..", "**", "++"],
    }

    # my_params = {
    #     "ncol": 3,  # 图例列数
    #     "anchor": (0.5, 1.25),  # 图例位置
    #     "columnspacing": 2.5,  # 横向图例间距
    #     "labelspacing": 1.5,  # 纵向图例间距
    #     "handletextpad": 0.5,  # 文字距离
    #     "handleheight": 0.6,  # 图例高度
    #     "handlelength": 1.2,  # 图例宽度
    #     "bar_width": 0.2,
    #     "bar_line": 1.0,
    #     "colors": [
    #         "C2",
    #         "C0",
    #         "C1",
    #     ],
    #     "hatchs": ["xx", "**", "..", "++"],
    # }

    labels = ["NoRAG", "RAG", "GraphRAG"]
    xticks = ["RGB", "DragonBall", "MultiHop"]
    # xticks = ["RGB", "MultiHop", "DragonBall"]
    #   xlabels = ['(a)', '(b)']
    # xlabel = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    # ylabel = ["Norm. Input Length", "Norm. TTFT"]
    ylabel = "TTFT (s)"

    # 5 entities 10 limits
    # Y = [  # llama3-8B
    #     # (rgb, dragonball, multiho)
    #     [0.03, 0.03, 0.03],  # norag
    #     [0.16, 0.15, 0.11],  # graphrag
    # ]

    # 5 entities 30 limits
    Y = [  # llama3-8B
        # (rgb, dragonball, multiho)
        [0.03, 0.03, 0.03],  # norag
        # [0.22, 0.46, 0.45],# vectorrag
        [0.22, 0.35, 0.19],  # vectorrag
        [0.36, 0.39, 0.20],  # graphrag
    ]

    ylim = (0, 0.5)

    yticks = np.round(np.linspace(*ylim, num=6), 1)
    # yticks = np.round(np.linspace(*ylim, num=5), 2)

    generate_cost(
        params,
        my_params,
        Y,
        labels,
        None,
        ylabel,
        xticks,
        yticks,
        ylim,
        figpath="generate_cost_llama3-8B_revision.pdf",
    )

    # 5 entities 10 limits
    # Y = [  # qwen-34B
    #     # (rgb, dragonball, multiho)
    #     [0.06, 0.06, 0.07],  # norag
    #     [0.44, 0.4, 0.30],  # graphrag
    # ]

    # 5 entities 30 limits
    Y = [  # qwen-34B
        # (rgb, dragonball, multiho)
        [0.06, 0.06, 0.07],  # norag
        # [0.58, 1.61, 1.54],  # vectorrag
        [0.58, 0.91, 0.51],  # vectorrag
        [1.03, 1.06, 0.55],  # graphrag
        # [0.12, 0.12, 0.12],  # norag
        # [1.60, 1.65, 0.87],  # graphrag
    ]

    ylim = (0, 1.2)
    yticks = np.round(np.linspace(*ylim, num=5), 1)

    generate_cost(
        params,
        my_params,
        Y,
        labels,
        None,
        ylabel,
        xticks,
        yticks,
        ylim,
        figpath="generate_cost_qwen2.5-34b_revision.pdf",
    )
