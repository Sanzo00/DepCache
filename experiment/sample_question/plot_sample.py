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
    yrotation=20,
    texts=None,
    dataset_name=None,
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
        offset = np.arange(m) - (m) // 2 + 0.5
        print(offset)
        # print(offset)
        # print(xticks)

        ax.set_xticks(np.arange(n), xticks, rotation=yrotation)
        # yticks_str = [f"{x:.0f}" for x in yticks]
        # ax.set_yticks(yticks, yticks_str, rotation=0)
        ax.set_yticks(yticks, yticks, rotation=0)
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

        text_y = np.array(Y)
        text_y[1] = text_y[1] - text_y[0]

        # for i, y in enumerate(text_y):
        #     if i > 0:
        #         print(i, y)
        #         for j, (t_x, t_y) in enumerate(zip(ind + (offset[i] * width), y)):
        #             color = "red" if t_y < 0 else "green"
        #             text = f"{t_y:.1f}%" if abs(t_y) < 10 else f"{t_y:.0f}%"
        #             if t_y > 0:
        #                 text = "+" + text
        #             plt.text(
        #                 t_x, Y[i][j] + 2, text, fontsize=5, ha="center", color=color
        #             )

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
        if dataset_name:
            ax.text(
                0.5,
                -0.26,  # x, y 都是以 Axes 坐标系为单位
                dataset_name,
                transform=ax.transAxes,  # 使用 Axes 坐标
                ha="center",
                va="top",
                fontsize=11,
            )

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
        "ncol": 2,  # 图例列数
        "anchor": (0.5, 1.21),  # 图例位置
        "columnspacing": 2.5,  # 横向图例间距
        "labelspacing": 0.2,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 0.8,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.2,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            "C2",
            "C3",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    labels = ["SelfAttn", "DepAttn"]
    xticks = ["100", "200", "300", "400"]
    xlabel = "Number of Queries"
    #   xlabels = ['(a)', '(b)']
    # xlabel = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    # ylabel = ["Norm. Input Length", "Norm. TTFT"]

    ################# rgb
    Y = [
        # llama3-8B
        [  # (100, 200, 300, 400)
            [46.0, 48.0, 48.7, 49.3],  # baseline
            [49.0, 53.5, 54.3, 55.0],  # depcache
        ],
        # mistral-7b
        [  # (100, 200, 300, 400)
            [51.0, 52.0, 51.3, 53.0],  # baseline
            [53.0, 58.0, 60.7, 59.5],  # depcache
        ],
    ]

    ylim = (0, 80)
    yticks = np.linspace(*ylim, num=5, dtype=int)
    print(yticks)
    # yticks = np.round(np.linspace(*ylim, num=5), 2)

    for y, name in zip(Y, ["Llama3-8b", "Mistral-7B"]):
        ylabel = "Accuracy (%)"
        generate_cost(
            params,
            my_params,
            y,
            labels,
            xlabel,
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./pdf/rgb_{name}.pdf",
            yrotation=0,
            dataset_name="(a)RGB",
        )

    ################# multihop
    Y = [
        # llama3-8B
        [  # (100, 200, 300, 400)
            [81.0, 79.5, 77.0, 74.5],  # baseline
            [81.0, 81.0, 78.3, 77.0],  # depcache
        ],
        # mistral-7b
        [  # (100, 200, 300, 400)
            [79.0, 78.5, 78.0, 75.8],  # baseline
            [84.0, 83.0, 82.0, 80.8],  # depcache
        ],
    ]

    ylim = (0, 100)
    yticks = np.linspace(*ylim, num=5, dtype=int)
    print(yticks)
    # yticks = np.round(np.linspace(*ylim, num=5), 2)

    for y, name in zip(Y, ["Llama3-8b", "Mistral-7B"]):
        ylabel = "Accuracy (%)"
        generate_cost(
            params,
            my_params,
            y,
            labels,
            xlabel,
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./pdf/multihop_{name}.pdf",
            yrotation=0,
            dataset_name="(b)Multihop",
        )

    ################# dragonball
    Y = [
        # llama3-8B
        [  # (100, 200, 300, 400)
            [21.4, 22.6, 22.6, 22.7],  # baseline
            [24.2, 24.0, 23.2, 22.9],  # depcache
        ],
        # mistral-7b
        [  # (100, 200, 300, 400)
            [21.6, 22.4, 22.6, 23.0],  # baseline
            [27.8, 28.6, 28.3, 28.2],  # depcache
        ],
    ]

    ylim = (0, 40)
    yticks = np.linspace(*ylim, num=5, dtype=int)
    print(yticks)
    # yticks = np.round(np.linspace(*ylim, num=5), 2)

    for y, name in zip(Y, ["Llama3-8b", "Mistral-7B"]):
        ylabel = "Accuracy (%)"
        generate_cost(
            params,
            my_params,
            y,
            labels,
            xlabel,
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./pdf/dragonball_{name}.pdf",
            yrotation=0,
            dataset_name="(c)Dragonball",
        )

    ################# rgb300
    xticks = ["100", "200", "300"]
    Y = [
        # llama3-8B
        [  # (100, 200, 300)
            [71.0, 71.0, 70.3],  # baseline
            [73.0, 71.5, 70.7],  # depcache
        ],
        # mistral-7b
        [  # (100, 200, 300)
            [78.0, 77.5, 75.3],  # baseline
            [78.0, 78.5, 76.0],  # depcache
        ],
    ]

    ylim = (0, 100)
    yticks = np.linspace(*ylim, num=5, dtype=int)
    print(yticks)
    # yticks = np.round(np.linspace(*ylim, num=5), 2)

    for y, name in zip(Y, ["Llama3-8b", "Mistral-7B"]):
        ylabel = "Accuracy (%)"
        generate_cost(
            params,
            my_params,
            y,
            labels,
            xlabel,
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./pdf/rgb300_{name}.pdf",
            yrotation=0,
            dataset_name="(a)RGB",
        )
