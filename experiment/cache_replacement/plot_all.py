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
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel(ylabel, labelpad=2)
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
        text_yoffset = [-35, -47, -47]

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
        "figure.figsize": "5, 1.5",
    }

    my_params = {
        "ncol": 6,  # 图例列数
        # "anchor": (0.5, 1.2),  # 图例位置
        # "columnspacing": 2,  # 横向图例间距
        # "labelspacing": 1.5,  # 纵向图例间距
        # "handletextpad": 0.2,  # 文字距离
        # "handleheight": 1,  # 图例高度
        # "handlelength": 1.5,  # 图例宽度
        # "bar_width": 0.13,
        "anchor": (0.43, 1.35),  # 图例位置
        "columnspacing": 0.8,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.1,  # 文字距离
        "handleheight": 0.9,  # 图例高度
        "handlelength": 1,  # 图例宽度
        "bar_width": 0.13,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            # "#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c"
            # "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252", "#252525",
        ],
        "hatchs": [
            # "xx", "..", "**", "++", "oo", "||"
            "//",
            "xx",
            "--",
            "++",
            "oo",
            "**",
        ],
        # hatches = ['//', '\\\\', '||', '--', '++', 'xx', 'oo', 'OO', '..', '**']
    }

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
            [6.798, 15.86, 28.938],  # LRU
            # [17.859, 32.019, 41.965], # LRU_F
            [13.578, 24.852, 38.98],  # LFU
            [11.878, 18.883, 35.098],  # PGDSF
            # [17.514, 36.072, 49.039], # PGDSF_F
            [16.734, 36.198, 48.762],  # LFU_F
        ],
        # parse_result ./result temporal
        [
            [44.886, 64.072, 68.404],  # LRU
            # [47.839, 66.893, 70.553], # LRU_F
            [42.597, 56.94, 66.47],  # LFU
            [45.636, 57.805, 66.639],  # PGDSF
            # [53.226, 69.406, 72.144], # PGDSF_F
            [49.928, 69.186, 71.817],  # LFU_F
        ],
        # parse_result ./result zipf
        [
            [36.889, 52.848, 63.641],  # LRU
            # [46.961, 60.89, 66.072], # LRU_F
            [44.628, 58.154, 66.398],  # LFU
            [45.397, 59.881, 66.872],  # PGDSF
            # [50.98, 64.901, 71.485], # PGDSF_F
            [48.13, 63.224, 69.08],  # LFU_F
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
        "figure.figsize": "14, 1.8",
    }

    # labels = ["LRU", "LRU_L", "LFU", "LFU_L", "PGDSF", "PGDSF_L"]
    labels = ["LRU", "LFU", "PGDSF", "LACR (ours)"]

    xticks = [4, 8, 16]

    # filter_Y = []
    # for Y in all_Y:
    #     # print(len(Y))
    #     filter_Y.append([Y[0], Y[2], Y[4], Y[3]])
    #     # print(len(filter_Y[-1]))

    my_params = {
        "ncol": 6,  # 图例列数
        "anchor": (-0.8, 1.35),  # 图例位置
        "columnspacing": 3.5,  # 横向图例间距
        "labelspacing": 1.5,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 0.8,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.2,
        "bar_line": 1,
        "colors": [
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
        ],
        "hatchs": [
            "xx",
            "..",
            "**",
            "++",
            "oo",
            "||",
            "//",
            "xx",
            "--",
            "++",
            "oo",
            "**",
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
        figpath=f"./pdf/cache_revision.pdf",
        xrotation=0,
        one=False,
        titles=titles,
    )
