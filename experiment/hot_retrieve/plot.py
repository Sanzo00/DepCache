import json
import os

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np
import pylab

from utils.base import file_exist, get_date_now, read_json, save_to_json


def plot_cdf(
    access_counts_list,
    datasets,
    plot_params,
    my_params,
    xlabel="Ratio of Entities (%)",
    ylabel="CDF (%)",
    xticks=np.linspace(0, 100, 5),
    yticks=np.linspace(0, 100, 5),
    xlims=(0, 100),
    ylims=(0, 100),
    figpath="cdf_access_counts_all.pdf",
    texts_pos=None,
    show_legend=True,
    text_font_size=9,
):
    pylab.rcParams.update(plot_params)
    plt.rcParams["pdf.fonttype"] = 42

    fig = plt.figure(figsize=my_params.get("figsize", (7, 1.5)))
    axes = [plt.subplot(1, 3, i + 1) for i in range(3)]

    fig.subplots_adjust(wspace=0.25)

    for idx, (access_counts, dataset, ax) in enumerate(
        zip(access_counts_list, datasets, axes)
    ):
        access_counts = np.array(sorted(access_counts, reverse=True))
        cdf = np.cumsum(access_counts) / np.sum(access_counts) * 100
        n = len(cdf)
        x = np.arange(0, n) / n * 100

        ax.set_ylim(*ylims)
        ax.set_xlim(*xlims)
        ax.set_yticks(yticks)
        ax.set_xticks(xticks)

        # Plot baseline (uniform)

        # Plot actual CDF
        ax.plot(
            x,
            cdf,
            color="blue",
            # color="C0",
            zorder=1,
            label="Graph Retrieve",
        )

        ax.plot(
            np.linspace(*xlims, 10),
            np.linspace(*ylims, 10),
            color="orange",
            # color="green",
            # color="C1",
            alpha=0.7,
            label="Uniform Distribution",
        )

        # Marker for a specific x
        target = 20
        index = np.abs(x - target).argmin()
        ax.scatter(x[index], cdf[index], c="red", s=15, zorder=2)

        # Annotate
        text_x_pos = min(100, x[index] + 38)
        text_y_pos = max(0, cdf[index] - 20)
        ax.text(
            text_x_pos,
            text_y_pos,
            f"({x[index]:.0f}%,{cdf[index]:.0f}%)",
            fontsize=text_font_size,
            color="red",
            ha="right",
        )

        ax.set_xlabel(xlabel, fontsize=10)
        if idx == 0:
            ax.set_ylabel(ylabel)

        ax.grid(True, alpha=0.7)

    # Optional label annotations under each subplot
    if texts_pos:
        for ax, (pos, label) in zip(axes, texts_pos):
            ax.text(*pos, label, fontsize=11)

    # plt.tight_layout(rect=[0, 0, 0.95, 0.9])

    if show_legend:
        fig.legend(
            ["Graph Retrieve", "Uniform Distribution"],
            # ["Uniform Distribution", "Graph Retrieve"],
            # loc="upper center",
            # bbox_to_anchor=(0.5, 1.2),
            # fontsize=10,
            # ncol=2,
            # frameon=False,
            ncol=my_params["ncol"],
            bbox_to_anchor=my_params["anchor"],
            columnspacing=my_params["columnspacing"],
            labelspacing=my_params["labelspacing"],
            handletextpad=my_params["handletextpad"],
            handleheight=my_params["handleheight"],
            handlelength=my_params["handlelength"],
        )

    plt.savefig(figpath, dpi=300, bbox_inches="tight", format="pdf", pad_inches=0.02)

    # plt.savefig(figpath, dpi=1000, bbox_inches="tight", pad_inches=0.02, format="pdf")

    print(f"{figpath} is saved.")
    plt.close()


if __name__ == "__main__":

    plot_params = {
        "axes.labelsize": "11",
        "xtick.labelsize": "11",
        "ytick.labelsize": "11",
        "lines.linewidth": 1.5,
        "legend.fontsize": "11",
        "figure.figsize": "4, 2.5",
        "legend.loc": "upper center",
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        #     "figsize": (7, 1.5),
        # }
        "ncol": 2,  # 图例列数
        "figsize": (7, 1.5),
        "anchor": (0.5, 1.2),  # 图例位置
        "columnspacing": 4.5,  # 横向图例间距
        "labelspacing": 0.2,  # 纵向图例间距
        "handletextpad": 0.5,  # 文字距离
        "handleheight": 0.8,  # 图例高度
        "handlelength": 1.5,  # 图例宽度
        "bar_width": 0.18,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            "C2",
            "C3",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    texts_pos = [
        (30, -58, "(a) RGB"),
        (20, -58, "(b) DragonBall"),
        (25, -58, "(c) MultiHop"),
    ]
    texts_pos = [((x, y), label) for x, y, label in texts_pos]

    directory = "./result/"
    dataset_mapping = {"rgb": "RGB", "multihop": "MultiHop", "dragonball": "DragonBall"}
    dataset_access_counts = {}
    if not os.path.exists(directory):
        raise FileNotFoundError(f"目录 {directory} 不存在")

    for filename in os.listdir(directory):
        if filename.endswith(".json"):
            file_path = os.path.join(directory, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                dataset = data.get("dataset")
                entity_frequency = data.get("entity_frequency")

                if dataset is not None and entity_frequency is not None:
                    dataset = dataset.lower()
                    dataset = dataset_mapping.get(dataset, dataset)
                    dataset_access_counts[dataset] = entity_frequency

            except json.JSONDecodeError:
                print(f"无法解析 JSON 文件: {file_path}")
            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {str(e)}")

    datasets = ["RGB", "DragonBall", "MultiHop"]
    access_counts_list = [
        dataset_access_counts[ds] for ds in datasets if ds in dataset_access_counts
    ]

    limit = 20
    method = f"embedding_{limit}"
    output_file_name = f"./pdf/{method}_hot_retrieve.pdf"

    plot_cdf(
        access_counts_list=access_counts_list,
        datasets=datasets,
        plot_params=plot_params,
        my_params=my_params,
        figpath="./pdf/embedding20_hot_retrieve.pdf",
        texts_pos=texts_pos,
    )
