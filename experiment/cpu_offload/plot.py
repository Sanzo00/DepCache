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
        yticks_str = [f"{x:.2f}" for x in yticks]
        ax.set_yticks(yticks, yticks_str, rotation=0)
        #   ax.set_yticks()
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel(ylabel, labelpad=5)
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
        "figure.figsize": "4, 2.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 3,  # 图例列数
        "anchor": (0.5, 1.2),  # 图例位置
        "columnspacing": 2.5,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 1,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.25,
        "bar_line": 1.0,
        "colors": [
            "C2",
            "C1",
            "C0",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    labels = ["dep", "dep-cpu"]
    xticks = ["RGB", "MultiHop", "DragonBall"]
    #   xlabels = ['(a)', '(b)']
    # xlabel = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    # ylabel = ["Norm. Input Length", "Norm. TTFT"]
    # ylabel = "TTFT (s)"
    ylabel = "Normalized Speedup"

    Y = [  # llama3-8B
        # (rgb, multiho, dragonball)
        # [0.667058, 0.200502, 0.221263],  # dep
        # [0.276825, 0.176537, 0.189378],  # dep-cpu
        # normalize
        [1, 1, 1],  # dep
        [2.41, 1.14, 1.17],  # dep-cpu
    ]

    ylim = (0, 2.5)

    yticks = np.linspace(*ylim, num=6)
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
        figpath="./pdf/cpu_offload_llama3-8B_normalize.pdf",
    )

    Y = [  # qwen-14B
        # (rgb, multiho, dragonball)
        # [0.870388, 0.34564, 0.340841],  # dep
        # [0.231022, 0.226959, 0.273469],  # dep-cpu
        # normalize
        [1, 1, 1],  # dep
        [3.77, 1.52, 1.25],  # dep-cpu
    ]

    ylim = (0, 4.0)
    yticks = np.linspace(*ylim, num=6)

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
        figpath="./pdf/cpu_offload_qwen2.5-14b_normalize.pdf",
    )

    Y = [  # qwen-32B
        # (rgb, multiho, dragonball)
        # [1.334335, 0.487349, 0.449716],  # dep
        # [0.409291, 0.283243, 0.35184],  # dep-cpu
        # normalize
        [1, 1, 1],  # dep
        [3.26, 1.72, 1.28],  # dep-cpu
    ]

    ylim = (0, 3.5)
    yticks = np.linspace(*ylim, num=6)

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
        figpath="./pdf/cpu_offload_qwen2.5-32b_normalize.pdf",
    )
