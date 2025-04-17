import json
import os

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np

from utils import create_dir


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
    xlim,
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
        ax.set_xlim(*xlim)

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


# 提取数据
def load_data_from_directory(base_dir, model_name, dataset_list, token_lengths):
    data = {}
    for dataset in dataset_list:
        data[f"{model_name}_{dataset}"] = {"SelfAttn": [0] * 8, "DepAttn": [0] * 8}

    dir_path = os.path.join(base_dir, model_name)
    if not os.path.exists(dir_path):
        print(f"Directory {dir_path} does not exist.")
        return data

    for file_name in os.listdir(dir_path):
        if not file_name.endswith(".json"):
            continue

        dataset = None
        for ds in dataset_list:
            if ds.lower() in file_name.lower():
                dataset = ds
                break
        if not dataset:
            continue

        if "sglang_depattn" in file_name.lower():
            attn_type = "DepAttn"
        elif "sglang" in file_name.lower():
            attn_type = "SelfAttn"
        else:
            raise ValueError(f"No valid attn_type in {file_name}")

        token_idx = -1
        for i, token in enumerate(token_lengths):
            if f"token_{token}.json" in file_name:
                token_idx = i
                break
        assert token_idx != -1, f"No valid token length found in {file_name}"

        file_path = os.path.join(dir_path, file_name)
        assert os.path.exists(file_path), f"File {file_path} does not exist!"
        try:
            with open(file_path, "r") as f:
                json_data = json.load(f)
                if json_data and isinstance(json_data, list) and len(json_data) > 0:
                    avg_time = json_data[-1].get("average_time", 0)
                    data[f"{model_name}_{dataset}"][attn_type][token_idx] = avg_time
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    return data


if __name__ == "__main__":

    params = {
        "axes.labelsize": "11",
        "xtick.labelsize": "11",
        "ytick.labelsize": "11",
        "lines.linewidth": 1,
        "legend.fontsize": "11",
        "figure.figsize": "4, 2.3",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 2,  # 图例列数
        "anchor": (0.505, 1.28),  # 图例位置
        "columnspacing": 2,  # 横向图例间距
        "labelspacing": 0.3,  # 纵向图例间距
        "handletextpad": 0.3,  # 文字距离
        "handleheight": 0.6,  # 图例高度
        "handlelength": 1.1,  # 图例宽度
        "bar_width": 0.25,
        "bar_line": 1.0,
        "colors": [
            "C0",
            "C1",
            # "#6baed6",
            "C2",
            "C3",
            # "#fdae6b",
            # "#ffbb78"
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    data_config = {
        "Llama3-8B_RGB_ylim": (0, 1.5),
        "Llama3-8B_RGB_yticks": np.linspace(*(0, 1.5), num=4),
        "Llama3-8B_MultiHop_ylim": (0, 1.5),
        "Llama3-8B_MultiHop_yticks": np.linspace(*(0, 1.5), num=4),
        "Mistral0.3-7B_RGB_ylim": (0, 2),
        "Mistral0.3-7B_RGB_yticks": np.linspace(*(0, 2), num=5),
        "Mistral0.3-7B_MultiHop_ylim": (0, 2),
        "Mistral0.3-7B_MultiHop_yticks": np.linspace(*(0, 2), num=5),
        "Qwen2.5-14B_RGB_ylim": (0, 3),
        "Qwen2.5-14B_RGB_yticks": np.linspace(*(0, 3), num=6),
        "Qwen2.5-14B_MultiHop_ylim": (0, 3),
        "Qwen2.5-14B_MultiHop_yticks": np.linspace(*(0, 3), num=6),
        "Qwen2.5-32B_RGB_ylim": (0, 4),
        "Qwen2.5-32B_RGB_yticks": np.linspace(*(0, 4), num=5),
        "Qwen2.5-32B_MultiHop_ylim": (0, 4),
        "Qwen2.5-32B_MultiHop_yticks": np.linspace(*(0, 4), num=5),
    }

    model_list = ["Llama3-8B", "Qwen2.5-32B"]
    dataset_list = ["RGB", "MultiHop"]

    xticks = ["1k", "2k", "3k", "4k", "5k", "6k", "7k", "8k"]
    token_lengths = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]

    # labels = ["SelfAttn", "DepAttn (our)"]
    # labels = ["SelfAttn", "DepAttn (with kv cache)", "DepAttn"]
    ylabel = "TTFT (s)"
    # xlabel = "Input Prompt Length"
    xlabel = "Prompt Length"
    xlim = (-0.5, 7.5)

    create_dir("./pdf/TTFT_all")

    for model in model_list:

        data_wocache = load_data_from_directory(
            "./log/TTFT", model, dataset_list, token_lengths
        )
        data_cache = load_data_from_directory(
            "./log/TTFT_cache", model, dataset_list, token_lengths
        )

        for dataset in dataset_list:

            print(f"### {model}_{dataset}")

            selfattn_wocache = data_wocache[f"{model}_{dataset}"]["SelfAttn"]
            selfattn_cache = data_cache[f"{model}_{dataset}"]["SelfAttn"]
            selfattn_avg = np.average([selfattn_wocache, selfattn_cache], axis=0)

            depattn_wocache = data_wocache[f"{model}_{dataset}"]["DepAttn"]
            depattn_cache = data_cache[f"{model}_{dataset}"]["DepAttn"]

            # print("SelfAttn_cache:", [f"{x:.3f}" for x in selfattn_cache])
            # print("SelfAttn_wocache:", [f"{x:.3f}" for x in selfattn_wocache])
            # print("SelfAttn_avg:", [f"{x:.3f}" for x in selfattn_avg])

            # print("DepAttn_cache:", [f"{x:.3f}" for x in depattn_cache])
            # print("DepAttn_wocache:", [f"{x:.3f}" for x in depattn_wocache])

            speedup = [round(s / d, 2) for s, d in zip(selfattn_avg, depattn_wocache)]
            print(
                f"Speedup over avg (wocache): {speedup}, min {min(speedup)}, max {max(speedup)}"
            )

            speedup = [round(s / d, 2) for s, d in zip(selfattn_avg, depattn_cache)]
            print(
                f"Speedup over avg (cache): {speedup}, min {min(speedup)}, max {max(speedup)}"
            )

            speedup = [
                round(s / d, 2) for s, d in zip(selfattn_wocache, depattn_wocache)
            ]
            print(
                f"Speedup (wocache): {speedup}, min {min(speedup)}, max {max(speedup)}"
            )

            speedup = [round(s / d, 2) for s, d in zip(selfattn_cache, depattn_cache)]
            print(f"Speedup (cache): {speedup}, min {min(speedup)}, max {max(speedup)}")

            speedup = [
                round(s / d, 2) for s, d in zip(selfattn_wocache, selfattn_cache)
            ]
            print(
                f"Speedup (selfattn wocache/cache): {speedup}, min {min(speedup)}, max {max(speedup)}"
            )

            speedup = [round(s / d, 2) for s, d in zip(depattn_wocache, depattn_cache)]
            print(
                f"Speedup (depattn wocache/cache): {speedup}, min {min(speedup)}, max {max(speedup)}"
            )

            # Y = [selfattn_avg, depattn_wocache, depattn_cache]
            # labels = ["SelfAttn", "DepAttn", "DepAttn (with kv cache)"]
            # Y = [selfattn_wocache, selfattn_cache, depattn_wocache, depattn_cache]
            # labels = ["SelfAttn", "SelfAttn (with kv cache)", "DepAttn", "DepAttn (with kv cache)"]

            # Y = [selfattn_wocache, depattn_wocache, selfattn_cache, depattn_cache]
            # labels = [
            #     "SelfAttn",
            #     "DepAttn",
            #     "SelfAttn (with kv cache)",
            #     "DepAttn (with kv cache)",
            # ]

            Y = [selfattn_wocache, depattn_wocache, depattn_cache]
            labels = [
                "SelfAttn",
                "DepAttn",
                # "SelfAttn (with kv cache)",
                "DepAttn (w/ kv cache)",
            ]

            figpath = f"./pdf/TTFT_all/{model}_{dataset}.pdf"
            plot(
                params,
                my_params,
                Y,
                labels,
                xlabel,
                ylabel,
                xticks,
                yticks=data_config[f"{model}_{dataset}_yticks"],
                ylims=data_config[f"{model}_{dataset}_ylim"],
                xlim=xlim,
                figpath=figpath,
            )
            print()
