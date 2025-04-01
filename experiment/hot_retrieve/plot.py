import json
import os

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np

from utils.base import file_exist, get_date_now, read_json, save_to_json


def plot_cdf_all(
    access_counts_list, datasets, output_file_name="cdf_access_counts_all.png"
):

    fig = plt.figure(figsize=(12, 2.5))
    axes = [plt.subplot(1, 3, i + 1) for i in range(3)]
    labels = ["(a)", "(b)", "(c)"]
    for idx, (access_counts, dataset, ax, label) in enumerate(
        zip(access_counts_list, datasets, axes, labels)
    ):

        access_counts = np.array(sorted(access_counts, reverse=True))
        cdf = np.cumsum(access_counts) / np.sum(access_counts) * 100

        n = len(cdf)
        x = np.arange(0, n) / n * 100

        ax.set_ylim(0, 100)
        ax.set_xlim(0, 100)
        ax.set_yticks(np.linspace(0, 100, 5))
        ax.set_xticks(np.linspace(0, 100, 5))

        # Plot uniform
        ax.plot(
            np.linspace(0, 100, 10), np.linspace(0, 100, 10), color="orange", alpha=0.7
        )

        # Plot CDF curve
        ax.plot(x, cdf, color="blue", zorder=1)

        target = 20
        index = np.abs(x - target).argmin()

        text_x_pos = min(100, x[index] + 20)
        text_y_pos = min(100, cdf[index] + 10)
        print(text_x_pos, text_y_pos)
        ax.text(
            text_x_pos,
            text_y_pos,
            f"({x[index]:.0f}%,{cdf[index]:.0f}%)",
            fontsize=11,
            color="red",
            ha="right",
        )
        ax.scatter(x[index], cdf[index], c="r", s=15, zorder=2)

        ax.set_xlabel(
            f"Ratio of entities (%)\n\n{label} {dataset}", fontsize=10, labelpad=10
        )
        ax.grid(True)

    fig.text(0.001, 0.6, "CDF (%)", va="center", rotation=90, fontsize=10)
    # 调整布局
    plt.tight_layout(rect=[0, 0, 0.95, 0.9])

    fig.legend(
        ["Uniform Distribution", "Graph Retrieve"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=10,
        ncol=2,
        frameon=False,
    )

    plt.savefig(output_file_name, dpi=300, bbox_inches="tight")
    print(f"save to {output_file_name}")


if __name__ == "__main__":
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
    output_file_name = f"./pdf/{method}_hot_retrieve_{get_date_now()}.pdf"
    plot_cdf_all(
        access_counts_list=access_counts_list,
        datasets=datasets,
        output_file_name=output_file_name,
    )
