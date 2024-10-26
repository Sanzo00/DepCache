import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab


def plot_stack_bar(plot_params,
                   my_params,
                   Y,
                   labels,
                   xlabel,
                   ylabel,
                   xticks=None,
                   figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    colors = my_params['colors']
    hatchs = my_params['hatchs']  # noqa F841

    fig, ax = plt.subplots()

    n = Y.shape[1]
    ind = np.arange(n)  # the x locations for the groups
    pre_bottom = np.zeros(len(Y[0]))
    for i, y in enumerate(Y[:-1]):
        # alpha = 0.7 if 0 < i < 3 else 1
        alpha = 1
        plt.bar(
            ind,
            y,
            width,
            color=colors[i],
            # hatch=hatchs[i],
            alpha=alpha,
            label=labels[i],
            bottom=pre_bottom,
            linewidth=params['lines.linewidth'],
            edgecolor='black')
        pre_bottom += y

    plt.xticks(np.arange(n), xticks, rotation=0)

    ax.set_xticks(np.arange(n), xticks, rotation=0)
    ax.tick_params(axis='x', pad=5)
    ax.set_ylim(0, 100)
    # ax.plot(list(range(0,n,1)), [50] * (n))
    # ax.set_xlim(-0.5, 2.5)
    # ax.set_xlim(-0.5, 1.5)
    # print(ax.get_xlim())
    # exit(0)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax)
    ax.hlines(y=50,
              xmin=xmin,
              xmax=xmax,
              colors='gray',
              linestyles='--',
              label='_nolegend_')

    # ax.bar(ax.get_xlim()[0], 80, color='red')

    plt.legend(labels,
               ncol=my_params['ncol'],
               bbox_to_anchor=my_params['anchor'],
               columnspacing=my_params['columnspacing'],
               labelspacing=my_params['labelspacing'],
               handletextpad=my_params['handletextpad'],
               handleheight=my_params['handleheight'],
               handlelength=my_params['handlelength'])

    plt.xlabel(xlabel, labelpad=2)
    plt.ylabel(ylabel, labelpad=2)

    # axes = plt.gca()
    ax.spines[['right', 'top']].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines['bottom'].set_linewidth(params['lines.linewidth'])
    ax.spines['left'].set_linewidth(params['lines.linewidth'])
    ax.spines['right'].set_linewidth(params['lines.linewidth'])
    ax.spines['top'].set_linewidth(params['lines.linewidth'])

    figpath = 'plot.pdf' if not figpath else figpath
    plt.savefig(figpath,
                dpi=1000,
                bbox_inches='tight',
                pad_inches=0,
                format='pdf')
    print(figpath, 'is plot.')
    plt.close()


def plot_bar(plot_params,
             my_params,
             Y,
             label,
             xlabel,
             ylabel,
             xticks=None,
             figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    # colors = my_params['colors']
    # hatchs = my_params['hatchs']  # noqa F841

    fig, ax = plt.subplots()

    n = len(Y)
    ind = np.arange(n)  # the x locations for the groups
    # pre_bottom = np.zeros(len(Y[0]))
    alpha = 1
    plt.bar(
        ind,
        Y,
        width,
        color='C1',
        # hatch=hatchs[i],
        alpha=alpha,
        label=label,
        # bottom=pre_bottom,
        linewidth=params['lines.linewidth'],
        edgecolor='black')

    plt.xticks(np.arange(n), xticks, rotation=0)

    ax.set_xticks(np.arange(n), xticks, rotation=0)
    ax.tick_params(axis='x', pad=5)
    ax.set_ylim(0, 100)
    # ax.plot(list(range(0,n,1)), [50] * (n))
    # ax.set_xlim(-0.5, 2.5)
    # ax.set_xlim(-0.5, 1.5)
    # print(ax.get_xlim())
    # exit(0)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax)
    ax.hlines(y=50,
              xmin=xmin,
              xmax=xmax,
              colors='gray',
              linestyles='--',
              label='_nolegend_')

    # ax.bar(ax.get_xlim()[0], 80, color='red')

    # plt.legend(labels,
    #            ncol=my_params['ncol'],
    #            bbox_to_anchor=my_params['anchor'],
    #            columnspacing=my_params['columnspacing'],
    #            labelspacing=my_params['labelspacing'],
    #            handletextpad=my_params['handletextpad'],
    #            handleheight=my_params['handleheight'],
    #            handlelength=my_params['handlelength']
    #            )

    plt.xlabel(xlabel, labelpad=2)
    plt.ylabel(ylabel, labelpad=2)

    # axes = plt.gca()
    ax.spines[['right', 'top']].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines['bottom'].set_linewidth(params['lines.linewidth'])
    ax.spines['left'].set_linewidth(params['lines.linewidth'])
    ax.spines['right'].set_linewidth(params['lines.linewidth'])
    ax.spines['top'].set_linewidth(params['lines.linewidth'])

    figpath = 'plot.pdf' if not figpath else figpath
    plt.savefig(
        figpath,
        dpi=1000,
        bbox_inches='tight',
        pad_inches=0,
        # pad_inches=0.05,
        format='pdf')
    print(figpath, 'is plot.')
    plt.close()


def normalized_Y(Y):
    col_sum = Y.sum(axis=0)
    Y = Y / col_sum[np.newaxis, :]
    return Y


def process_data(times):
    times_np = np.array(times)
    redundant_time = times_np[:-1, :].sum(axis=0)
    run_times = times_np[-1, :]
    actual_time = run_times - redundant_time
    times_np[-1, :] = actual_time
    return normalized_Y(times_np) * 100


params = {
    'axes.labelsize': '11',
    'xtick.labelsize': '11',
    'ytick.labelsize': '11',
    'lines.linewidth': 1,
    'legend.fontsize': '10',
    'figure.figsize': '4, 2',
    'legend.loc': 'upper center',  #[]"upper right", "upper left"]
    'legend.frameon': False,
    'font.family': 'Arial',
    'font.serif': 'Arial',
}


def plot_retrieve_redundant():
    my_params = {
        'ncol': 2,  # 图例列数
        'anchor': (0.5, 1.25),  # 图例位置
        'columnspacing': 1,  # 横向图例间距
        'labelspacing': 0.5,  # 纵向图例间距
        'handletextpad': 0.2,  # 文字距离
        'handleheight': 0.7,  # 图例高度
        'handlelength': 1.2,  # 图例宽度
        'bar_width': 0.25,
        'colors': ['C0', 'C1', 'C2'],
        'hatchs': ['xx', '..', '**', '++'],
        # 'fontsize': 11,
    }

    labels = ['Redundant Retrieve', 'Redundant Generate', 'Actual Computation']
    #   xticks = [f'data{i}' for i in range(3)]

    xticks = ['RGB', 'Multihop']
    xlabel = 'Dataset'
    ylabel = 'Norm. Execute Time (%)'

    # # 30 kg sequences
    # times = [
    #     [0.095, 0.073],  # redundant retrieve
    #     [1.696, 1.662],  # redundant generate
    #     [3.688, 2.833],  # run time
    # ]
    # Y = process_data(times)
    # plot_stack_bar(params,
    #                my_params,
    #                Y,
    #                labels,
    #                xlabel,
    #                ylabel,
    #                xticks,
    #                figpath='./pdf/redundant_30.pdf')

    # # 60 kg sequences
    # times = [
    #     [0.064, 0.069],  # redundant retrieve
    #     [3.229, 3.068],  # redundant generate
    #     [5.011, 4.231],  # run time
    # ]
    # Y = process_data(times)
    # plot_stack_bar(params,
    #                my_params,
    #                Y,
    #                labels,
    #                xlabel,
    #                ylabel,
    #                xticks,
    #                figpath='./pdf/redundant_60.pdf')

    # pruning 0, limit 5, ent 10
    times = [
        [0.085, 0.153],  # redundant retrieve
        [0.435, 1.38],  # redundant generate
        [3.709, 2.862],  # run time
    ]
    Y = process_data(times)
    plot_stack_bar(
        params,
        my_params,
        Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        figpath='./pdf/retrieve_redundant_pruning0_limit5_ent10.pdf')

    # pruning 0, limit 5, ent 15
    times = [
        [0.154, 0.239],  # redundant retrieve
        [0.828, 2],  # redundant generate
        [5.011, 3.943],  # run time
    ]
    Y = process_data(times)
    plot_stack_bar(
        params,
        my_params,
        Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        figpath='./pdf/retrieve_redundant_pruning0_limit5_ent15.pdf')

    # pruning 0, limit 5, ent 20
    times = [
        [0.222, 0.32],  # redundant retrieve
        [1.308, 2.642],  # redundant generate
        [6.356, 4.944],  # run time
    ]
    Y = process_data(times)
    plot_stack_bar(
        params,
        my_params,
        Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        figpath='./pdf/retrieve_redundant_pruning0_limit5_ent20.pdf')

    # pruning 0, limit 10, ent 20
    times = [
        [0.22, 0.315],  # redundant retrieve
        [1.607, 4.342],  # redundant generate
        [8.087, 7.463],  # run time
    ]
    Y = process_data(times)
    plot_stack_bar(
        params,
        my_params,
        Y,
        labels,
        xlabel,
        ylabel,
        xticks,
        figpath='./pdf/retrieve_redundant_pruning0_limit10_ent20.pdf')


def plot_generate_redundant():

    my_params = {
        'ncol': 2,  # 图例列数
        'anchor': (0.5, 1.25),  # 图例位置
        'columnspacing': 1,  # 横向图例间距
        'labelspacing': 0.5,  # 纵向图例间距
        'handletextpad': 0.2,  # 文字距离
        'handleheight': 0.7,  # 图例高度
        'handlelength': 1.2,  # 图例宽度
        'bar_width': 0.25,
        'colors': ['C0', 'C1', 'C2'],
        'hatchs': ['xx', '..', '**', '++'],
        # 'fontsize': 11,
    }

    # labels = ['Redundant Retrieve', 'Redundant Generate', 'Actual Computation']
    #   xticks = [f'data{i}' for i in range(3)]

    xticks = ['RGB', 'Multihop']
    xlabel = 'Dataset'
    ylabel = 'Norm. Execute Time (%)'

    times = [
        [2.567, 2.038],  # redundant generate
        [3.64, 3.032],  # run time
    ]
    Y = process_data(times)[0]
    plot_bar(params,
             my_params,
             Y,
             None,
             xlabel,
             ylabel,
             xticks,
             figpath='./pdf/generate_redundant_pruning0_limit5_ent10.pdf')

    times = [
        [3.692, 2.861],  # redundant generate
        [4.972, 3.973],  # run time
    ]
    Y = process_data(times)[0]
    plot_bar(params,
             my_params,
             Y,
             None,
             xlabel,
             ylabel,
             xticks,
             figpath='./pdf/generate_redundant_pruning0_limit5_ent15.pdf')

    times = [
        [4.851, 3.802],  # redundant generate
        [6.305, 4.941],  # run time
    ]
    Y = process_data(times)[0]
    plot_bar(params,
             my_params,
             Y,
             None,
             xlabel,
             ylabel,
             xticks,
             figpath='./pdf/generate_redundant_pruning0_limit5_ent20.pdf')

    times = [
        [6.955, 6.348],  # redundant generate
        [8.423, 7.51],  # run time
    ]
    Y = process_data(times)[0]
    plot_bar(params,
             my_params,
             Y,
             None,
             xlabel,
             ylabel,
             xticks,
             figpath='./pdf/generate_redundant_pruning0_limit10_ent20.pdf')


if __name__ == '__main__':

    # times = [
    #     # redundant retrieve; redundant generate; run time
    #     # [1.45, 0.885, 4.752],
    #     # [0.081, 1.238, 2.447],
    #     # [1.45, 0.885, 4.752],
    #     [1.45, 0.073, 1.45], # redundant retrieve
    #     [0.885, 1.662, 0.885], # redundant generate
    #     [4.752, 2.833, 4.752], # run time
    # ]

    plot_retrieve_redundant()
    plot_generate_redundant()
