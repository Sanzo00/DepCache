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
        "figure.figsize": "4, 2.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 3,  # 图例列数
        "anchor": (0.5, 1.2),  # 图例位置
        "columnspacing": 1.2,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.3,  # 文字距离
        "handleheight": 1,  # 图例高度
        "handlelength": 1.3,  # 图例宽度
        "bar_width": 0.25,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            "C2",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    # Y = [
    #     [  # llama3-8B
    #         # (rgb, multiho, dragonball)
    #         [0.567308, 0.308314, 0.49159],  # vllm
    #         [0.53241, 0.2933805, 0.49981],  # sglang
    #         [0.347715, 0.11811, 0.1571],  # depcache
    #     ],
    #     [  # mistral-7B
    #         # (rgb, multiho, dragonball)
    #         [0.724258, 0.35053, 0.568889],  # vllm,
    #         [0.68838, 0.34204, 0.5926],  # sglang,
    #         [0.424165, 0.1188387, 0.1643],  # depcache,
    #     ],
    #     [  # qwen2.5-14B
    #         # (rgb, multiho, dragonball)
    #         [0.879403428, 0.46379452, 0.736482507],  # vllm,
    #         [0.9102133, 0.457513199, 0.769689568],  # sglang,
    #         [0.52276706, 0.175601701, 0.226957647],  # depcache,
    #     ],
    #     [  # Qwen2.5-32B
    #         # (rgb, multiho, dragonball)
    #         [1.633447533, 0.857235236, 1.368631068],  # vllm,
    #         [1.623145036, 0.818022215, 1.363479432],  # sglang,
    #         [0.877730821, 0.263533769, 0.341196163],  # depcache,
    #     ],
    # ]
    Y = [
        [  # llama3-8B
            # (rgb, multiho, dragonball)
            [0.47157646, 0.324470904, 0.427104242],  # vllm
            [0.482855357, 0.313131584, 0.445964485],  # sglang
            [0.309233083, 0.127170060575008, 0.167320900238477],  # depcache
        ],
        [  # mistral-7B
            # (rgb, multiho, dragonball)
            [0.601711064, 0.378142725, 0.523038394],  # vllm,
            [0.640027808, 0.38247802, 0.558383928],  # sglang,
            [0.378061766, 0.13669709116220474, 0.1848571736078996],  # depcache,
        ],
        [  # qwen2.5-14B
            # (rgb, multiho, dragonball)
            [0.8574293618349685, 0.58962635, 0.805872294],  # vllm,
            [0.9201821223976686, 0.5653531551361084, 0.7979835867881775],  # sglang,
            [0.5498363381808566, 0.19999658912420273, 0.26953700414070714],  # depcache,
        ],
        [  # Qwen2.5-32B
            # (rgb, multiho, dragonball)
            [1.344622231, 0.865864375, 1.172434415],  # vllm,
            [1.370023769, 0.8449251040816307, 1.1913263499736786],  # sglang,
            [0.7778626078182889, 0.285568085, 0.374764729],  # depcache,
        ],
    ]

    labels = ["vLLM", "SGLang", "DepCache (ours)"]
    xticks = ["RGB", "MultiHop", "DragonBall"]
    #   xlabels = ['(a)', '(b)']
    # xlabel = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    # ylabel = ["Norm. Input Length", "Norm. TTFT"]
    ylabel = "TTFT (s)"

    ylims = [
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 2),
    ]

    yticks = [
        np.linspace(*ylims[0], num=6),
        np.linspace(*ylims[1], num=6),
        np.linspace(*ylims[2], num=6),
        np.linspace(*ylims[3], num=5),
    ]

    model_list = ["Llama3-8B", "Mistral0.3-7B", "Qwen2.5-14B", "Qwen2.5-32B"]

    for y, model, ytick, ylim in zip(Y, model_list, yticks, ylims):

        generate_cost(
            params,
            my_params,
            y,
            labels,
            None,
            ylabel,
            xticks,
            ytick,
            ylim,
            figpath=f"./pdf/TTFT_{model}.pdf",
        )
