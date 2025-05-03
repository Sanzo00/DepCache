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
        # depattn, depattn wo ft, depattn wo gkvr
        # text_y[2] = text_y[2] - text_y[1]
        # text_y[3] = text_y[3] - text_y[1]
        # text_y[1] -= text_y[0]

        # , depattn wo ft, depattn wo gkvr, depattn
        # text_y[1] -= text_y[3]
        # text_y[2] -= text_y[3]
        text_y[1] -= text_y[0]
        text_y[2] -= text_y[0]
        text_y[3] -= text_y[0]

        for i, y in enumerate(text_y):
            if i > 0:
                print(i, y)
                for j, (t_x, t_y) in enumerate(zip(ind + (offset[i] * width), y)):
                    color = "red" if t_y < 0 else "green"
                    text = f"{t_y:.1f}%" if abs(t_y) < 10 else f"{t_y:.0f}%"
                    if t_y > 0:
                        text = "+" + text
                    plt.text(
                        t_x, Y[i][j] + 2, text, fontsize=5, ha="center", color=color
                    )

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
        "anchor": (0.5, 1.25),  # 图例位置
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

    # labels = ["DepAttn (w/o FT)", "DepAttn (w/o GKVR)", "DepAttn", "SelfAttn"]
    # labels = ["SelfAttn", "DepAttn", "DepAttn (w/o FT)", "DepAttn (w/o GKVR)"]
    labels = ["SelfAttn", "DepAttn (w/o FT)", "DepAttn (w/o GKVR)", "DepAttn"]
    # xticks = ["RGB", "MultiHop", "DragonBall"]
    xticks = ["RGB", "MultiHop", "DragonBall"]
    #   xlabels = ['(a)', '(b)']
    # xlabel = ["(a) Input sequence length increase", "(b) Inference overhead increase"]
    # ylabel = ["Norm. Input Length", "Norm. TTFT"]

    ################# precision
    Y = [
        # llama3-8B
        [  # (rgb, multiho, dragonball)
            [71.6, 73.0, 12.9],  # selfattn
            [58.0, 72.0, 12.0],  # depattn wo ft
            # [-4.6, -6, 0], # depattn wo ape
            [68, 68.5, 13.5],  # depattn wo ape
            [72.6, 74.5, 17.7],  # depattn
        ],
        # mistral-7b
        [
            [77.1, 72.0, 21.6],  # selfattn
            # [77.3, 72.0, 21.6], # selfattn
            # [77, 77.5, 0], # depattn
            [57.0, 61.0, 19.1],  # depattn wo ft
            # [-7, -5, 0], # depattn wo ape
            [70, 72.5, 15.9],  # depattn wo ape
            [77.2, 77.5, 22.4],  # depattn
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
            "",
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./pdf/{name}.pdf",
            yrotation=0,
        )

    ################# precision
