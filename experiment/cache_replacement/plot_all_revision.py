import json
import os

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np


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
    xlims=None,
    figpath=None,
    xrotation=20,
    one=True,
    titles=[],
):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    width = my_params["bar_width"]
    colors = my_params["colors"]
    hatchs = my_params["hatchs"]

    # fig, ax = plt.subplots()

    h_legs, e_legs = [], []

    def one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims, xlims, text=False):
        n = len(Y[0])
        m = len(labels)
        ind = np.arange(n)
        offset = np.arange(m) - (m - 1) / 2 + 0
        ax.set_xticks(np.arange(n), xticks, rotation=xrotation)
        # yticks_str = [f"{x:.0f}" for x in yticks]
        # ax.set_yticks(yticks, yticks_str, rotation=0)
        ax.set_yticks(yticks, yticks, rotation=0)
        #   ax.set_yticks()
        ax.set_xlabel(xlabel, labelpad=2)
        ax.set_ylabel(ylabel, labelpad=2, fontsize=10.5)
        ax.set_ylim(*ylims)
        if xlims:
            print(xlims)
            ax.set_xlim(*xlims)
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

            # if text and i % 2:
            # if text and i == 3:
            #     improve = np.array(y) - np.array(Y[i - 1])
            #     print(f"{improve=}")
            #     for j, num in enumerate(improve):
            #         ax.text(
            #             j + (offset[i] * width),
            #             y[j] + 2,
            #             f"+{round(num,0):.0f}%",
            #             fontsize=7,
            #             color="red",
            #             ha="center",
            #         )

            # if text:
            #     # improve = np.array(y) - np.array(Y[i - 1])
            #     # print(f"{improve=}")
            #     for j, num in enumerate(y):
            #         ax.text(
            #             j + (offset[i] * width),
            #             y[j] + 2,
            #             # f"+{round(num,0):.0f}%",
            #             f"{round(num,1):.1f}",
            #             fontsize=5.5,
            #             color="black",
            #             ha="center",
            #         )

    h_legs = h_legs[: len(labels)]
    e_legs = e_legs[: len(labels)]

    # ax.set_xticks(np.arange(n), xticks, rotation=0)
    # ax.tick_params(axis='x', pad=5)
    # ax.set_ylim(*ylim)

    if one:
        ax = plt.subplot(111)
        one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims, xlims)
    else:

        text_offset = [0, -0.07, 0.16]
        # text_offset = [0.12, 0.05, 0.28]
        # text_yoffset = [-35, -47, -47]
        # text_yoffset = [-30, -39, -39]
        text_yoffset = [-35, -46, -46]

        for i, y in enumerate(Y):
            ax = plt.subplot(1, len(Y), i + 1)
            one_ax(ax, y, xlabel, ylabel, xticks, yticks[i], ylims[i], xlims, text=True)

            ax.text(
                text_offset[i],
                text_yoffset[i],
                titles[i],
                fontsize=params["axes.labelsize"] + 2,
                fontweight="bold",
            )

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
    if not one:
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

    labels = ["LRU", "LRU_L", "LFU", "LFU_L", "PGDSF", "PGDSF_L"]
    ylabel = "Cache Hit Rate (%)"
    xlabel = "GPU Memory Size (GB)"
    # req_dist_list = ["temporal", "zipf", "uniform"]
    # titles = ["(a) Temporal Distribution", "(b) Zipf Distribution", "(c) Uniform Distribution"]

    req_dist_list = ["uniform", "temporal", "zipf"]
    titles = [
        "(a) Uniform Distribution.",
        "(b) Temporal Distribution.",
        "(c) Zipf Distribution.",
    ]
    directory = "./result"

    all_ylim = [(0, 60), (0, 80), (0, 80)]
    all_yticks = [
        np.linspace(*(0, 100), num=5, dtype=int),
        np.linspace(*(0, 100), num=5, dtype=int),
        np.linspace(*(0, 100), num=5, dtype=int),
    ]

    Y = [
        # parse_result ./result uniform
        [
            [0.1248, 0.2061, 0.322],  # LPM
            [0.1374, 0.219, 0.3313],  # LSP
            [0.16734, 0.36198, 0.48762],  # LACR
            [0.2121, 0.4036, 0.5274],  # LACR w/ LPM
            [0.2269, 0.4134, 0.5266],  # LACR w/ LSP
        ],
        # parse_result ./result temporal
        [
            [0.4932, 0.6362, 0.6785],  # LPM
            [0.5045, 0.6513, 0.6905],  # LSP
            [0.49928, 0.69186, 0.71817],  # LACR
            [0.5777, 0.7002, 0.7298],  # LACR w/ LPM
            [0.6131, 0.7133, 0.7393],  # LACR w/ LSP
        ],
        # parse_result ./result zipf
        [
            [0.4502, 0.5616, 0.6447],  # LPM
            [0.463, 0.5747, 0.6422],  # LSP
            [0.4813, 0.63224, 0.6908],  # LACR
            [0.5282, 0.6561, 0.7263],  # LACR w/ LPM
            [0.5303, 0.6689, 0.7303],  # LACR w/ LSP
        ],
    ]

    Y = [
        # parse_result ./result uniform
        [
            [6.798, 15.86, 28.938],  # LRU
            [13.578, 24.852, 38.98],  # LFU
            [11.878, 18.883, 35.098],  # PGDSF
            [12.48, 20.61, 32.2],  # LPM
            [13.74, 21.9, 33.13],  # LSP
            [16.734, 36.198, 48.762],  # LACR (LFU_F)
            [21.21, 40.36, 52.74],  # LACR w/ LPM
            [22.69, 41.34, 52.66],  # LACR w/ LSP
            # [17.859, 32.019, 41.965], # LRU_F
            # [17.514, 36.072, 49.039], # PGDSF_F
        ],
        # parse_result ./result temporal
        [
            [44.886, 64.072, 68.404],  # LRU
            [42.597, 56.94, 66.47],  # LFU
            [45.636, 57.805, 66.639],  # PGDSF
            [49.32, 63.62, 67.85],  # LPM
            [50.45, 65.13, 69.05],  # LSP
            [49.928, 69.186, 71.817],  # LACR (LFU_F)
            [57.77, 70.02, 72.98],  # LACR w/ LPM
            [61.31, 71.33, 73.93],  # LACR w/ LSP
            # [47.839, 66.893, 70.553], # LRU_F
            # [53.226, 69.406, 72.144], # PGDSF_F
        ],
        # parse_result ./result zipf
        [
            [36.889, 52.848, 63.641],  # LRU
            [44.628, 58.154, 66.398],  # LFU
            [45.397, 59.881, 66.872],  # PGDSF
            [45.02, 56.16, 64.47],  # LPM
            [46.3, 57.47, 64.22],  # LSP
            [48.13, 63.224, 69.08],  # LACR (LFU_F)
            [52.82, 65.61, 72.63],  # LACR w/ LPM
            [53.03, 66.89, 73.03],  # LACR w/ LSP
            # [46.961, 60.89, 66.072], # LRU_F
            # [50.98, 64.901, 71.485], # PGDSF_F
        ],
    ]

    params = {
        "axes.labelsize": 11,
        "xtick.labelsize": "11",
        "ytick.labelsize": "11",
        "lines.linewidth": 1,
        "legend.fontsize": "11",
        # "figure.figsize": "4, 2.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
        # "figure.figsize": "14, 1.8",
        "figure.figsize": "14, 1.3",
    }

    # labels = ["LRU", "LRU_L", "LFU", "LFU_L", "PGDSF", "PGDSF_L"]
    # labels = ["LRU", "LFU", "PGDSF", "LACR (ours)"]

    labels = [
        "LRU",
        "LFU",
        "PGDSF",
        "LPM",
        "LSP",
        "LACR (ours)",
        "LACR w/ LPM",
        "LACR w/ LSP",
    ]

    xticks = [4, 8, 16]

    # filter_Y = []
    # for Y in all_Y:
    #     # print(len(Y))
    #     filter_Y.append([Y[0], Y[2], Y[4], Y[3]])
    #     # print(len(filter_Y[-1]))

    my_params = {
        "ncol": 8,  # 图例列数
        # "anchor": (-0.8, 1.37),  # 图例位置
        "anchor": (-0.75, 1.35),  # 图例位置
        "columnspacing": 3.5,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 0.8,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.105,
        "bar_line": 1,
        "colors": [
            "C0",
            "C1",
            "C2",
            # "C3",
            "C4",
            "C5",
            "C3",
            "C6",
            "C7",
            "C8",
        ],
        "hatchs": [
            "xx",
            "..",
            "**",
            # "++",
            "oo",
            "||",
            "++",
            "//",
            "--",
        ],
    }

    plot(
        params,
        my_params,
        # filter_Y,
        Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        all_yticks,
        all_ylim,
        figpath=f"./pdf/cache_scheduler_revision.pdf",
        xrotation=0,
        one=False,
        titles=titles,
    )
