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
    xlims=None,
    figpath=None,
    xrotation=20,
    texts=None,
):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    width = my_params["bar_width"]
    colors = my_params["colors"]
    hatchs = my_params["hatchs"]

    # fig, ax = plt.subplots()

    h_legs, e_legs = [], []

    def one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims, xlims):
        n = len(Y[0])
        m = len(labels)
        ind = np.arange(n)
        offset = np.arange(m) - (m - 1) / 2 + 0
        # print(offset)
        # print(xticks)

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

        if texts:

            if len(texts) == 2:
                texta, textb = texts
                ya, yb = Y

                for i, (text, y) in enumerate(zip(texta, ya)):
                    plt.text(
                        i - my_params["bar_width"] - 0.02, y + 2, text, fontsize=5.8
                    )

                for i, (text, y) in enumerate(zip(textb, yb)):
                    # print(text, y)
                    plt.text(i + 0.01, y + 2, text, fontsize=5.8)
            else:
                texta, textb, textc = texts
                ya, yb, yc = Y

                for i, (text, y) in enumerate(zip(texta, ya)):
                    plt.text(
                        i - my_params["bar_width"] * 1.5 + 0.02,
                        y + 2,
                        text,
                        fontsize=5.8,
                    )

                for i, (text, y) in enumerate(zip(textb, yb)):
                    plt.text(
                        i - my_params["bar_width"] * 0.5 + 0.02,
                        y + 2,
                        text,
                        fontsize=5.8,
                    )

                for i, (text, y) in enumerate(zip(textc, yc)):
                    plt.text(
                        i + my_params["bar_width"] * 0.5 + 0.02,
                        y + 2,
                        text,
                        fontsize=5.8,
                    )

        # for texta, textb in zip(texts):
        #     plt.text(0)

    h_legs = h_legs[: len(labels)]
    e_legs = e_legs[: len(labels)]

    # ax.set_xticks(np.arange(n), xticks, rotation=0)
    # ax.tick_params(axis='x', pad=5)
    # ax.set_ylim(*ylim)

    ax = plt.subplot(111)
    one_ax(ax, Y, xlabel, ylabel, xticks, yticks, ylims, xlims)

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

    labels = ["LRU", "LRU_F", "LFU", "LFU_F", "PGDSF", "PGDSF_F"]
    ylabel = "Cache Hit Rate (%)"
    xticks = ["1G", "2G", "3G", "4G"]

    yticks = np.linspace(0, 40, num=5, dtype=int)
    ylim = (0, 100)

    ################# precision
    Y = [  # llama3-8B
        # [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], # 1G
        # [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], # 1G
        # [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], # 1G
        # [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], # 1G
        [0.5, 0.5, 0.5, 0.5],  # LRU
        [0.6, 0.6, 0.6, 0.6],  # LRU_F
        [0.5, 0.5, 0.5, 0.5],  # LFU
        [0.7, 0.7, 0.7, 0.7],  # LFU_F
        [0.5, 0.5, 0.5, 0.5],  # PGDSF
        [0.8, 0.8, 0.8, 0.8],  # PGDSF_F
    ]
    Y = np.array(Y) * 100

    yticks = np.linspace(*ylim, num=5, dtype=int)
    print(yticks)

    # my_params['bar_width'] = 0.3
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
        figpath=f"./pdf/cache_G.pdf",
        xrotation=0,
    )
