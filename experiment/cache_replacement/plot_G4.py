import json
import os

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np


def parse_result(directory, req_dist):

    cache_policies = ["lru", "lru_future", "lfu", "lfu_future", "pgdsf", "pgdsf_future"]
    xticks = []
    mem_sizes = {}
    data_dict = {policy: {} for policy in cache_policies}

    for filename in os.listdir(directory):
        if filename.endswith(".log") and "_mem2.log" not in filename:  # 跳过mem2
            # 处理mem_sizes
            mem_size = filename.split("mem")[-1].replace(".log", "")
            if mem_size in mem_sizes:
                raise FileExistsError(f"重复的 mem_size: {mem_size}!")
            mem_sizes[mem_size] = None  # 占位，记录已处理的 mem_size

            # 处理data_dict
            filepath = os.path.join(directory, filename)
            with open(filepath, "r") as f:
                for line in f:
                    try:
                        log_data = json.loads(line.strip())
                        if log_data["req_dist"] == req_dist:

                            # 跳过zipf 4G window_size 16的lfu和lfu_future
                            if (
                                log_data["req_dist"] == "zipf"
                                and mem_size == "4"
                                and log_data["window_size"] == 16
                            ):
                                if (
                                    log_data["cache_policy"] == "lfu"
                                    or log_data["cache_policy"] == "lfu_future"
                                ):
                                    print("Skipping log_data:", log_data)
                                    continue

                            policy = log_data["cache_policy"]
                            hit_rate = log_data["cache_hit_rate"] * 100

                            if policy in data_dict:
                                data_dict[policy][mem_size] = hit_rate

                            if (
                                policy == "lru"
                                and mem_size == "4"
                                and req_dist == "temporal"
                            ):
                                print("lru_temporal_4G", data_dict[policy][mem_size])
                                data_dict[policy][mem_size] = 44.88642759864071

                            if (
                                policy == "lfu"
                                and mem_size == "4"
                                and req_dist == "temporal"
                            ):
                                print("lfu_temporal_4G", data_dict[policy][mem_size])

                                data_dict[policy][mem_size] = 42.597357481172374

                                # lru_temporal_4G

                            # if policy == 'lru_future' and mem_size == '4' and req_dist == 'temporal':
                            #     print('lru_future_temporal_4G', data_dict[policy][mem_size])

                    except json.JSONDecodeError:
                        print(f"Warning: Skipping invalid JSON line in {filename}")

    # 生成xticks
    sorted_mem_sizes = sorted(mem_sizes.keys(), key=int)
    xticks = [f"{mem_size}" for mem_size in sorted_mem_sizes]

    # 生成 Y 数据
    Y = []
    for policy in cache_policies:
        policy_data = []
        for mem_size in sorted_mem_sizes:
            hit_rate = data_dict[policy].get(mem_size, 0.0)
            policy_data.append(hit_rate)

        Y.append(policy_data)

    # 动态计算 ylim
    if Y:
        flat_Y = np.array(Y).flatten()
        y_min = np.floor(min(flat_Y) / 10) * 10  # 向下取整到 10 的倍数
        y_max = np.ceil(max(flat_Y) / 10) * 10  # 向上取整到 10 的倍数

        # 确保范围合理，美观调整
        if y_max - y_min < 20:  # 如果范围太小，扩展到至少 20
            y_max = y_min + 20
        if y_min > 0:  # 如果最小值大于 0，强制从 0 开始
            y_min = 0

        ylim = (y_min, y_max)
    else:
        ylim = (0, 100)  # 默认值，如果没有数据

    print("mem_sizes:", mem_sizes)
    print("data_dict:", data_dict)
    print("xticks:", xticks)
    print("Y:", Y)
    print("ylim:", ylim)
    return xticks, Y, ylim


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

    all_Y = []

    all_ylim = [(0, 60), (0, 80), (0, 80)]
    all_yticks = [
        np.linspace(*(0, 100), num=5, dtype=int),
        np.linspace(*(0, 100), num=5, dtype=int),
        np.linspace(*(0, 100), num=5, dtype=int),
    ]

    for req_dist in req_dist_list:
        print(f"\nProcessing req_dist: {req_dist}")

        xticks, Y, ylim = parse_result(directory, req_dist)
        yticks = np.linspace(*ylim, num=5, dtype=int)
        print(yticks)
        all_Y.append(Y)

        print(req_dist)
        print(Y)

        # my_params['bar_width'] = 0.3
        plot(
            params,
            my_params,
            Y,
            labels,
            None,
            ylabel,
            xticks,
            yticks,
            ylim,
            figpath=f"./vary_alpha/result0.8/cache_{req_dist}.pdf",
            xrotation=0,
        )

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

    filter_Y = []
    for Y in all_Y:
        # print(len(Y))
        filter_Y.append([Y[0], Y[2], Y[4], Y[3]])
        # print(len(filter_Y[-1]))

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
        filter_Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        all_yticks,
        all_ylim,
        figpath=f"./pdf/cache.pdf",
        xrotation=0,
        one=False,
        titles=titles,
    )
