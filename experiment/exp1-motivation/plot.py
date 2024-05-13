import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pylab as pylab


def normalized_Y(Y):
    col_sum = Y.sum(axis=0)
    Y = Y / col_sum[np.newaxis, :]
    return Y


def plot_simple_stack_bar(plot_params,
                          my_params,
                          Y,
                          labels,
                          xlabel,
                          ylabel,
                          anchor=None,
                          figpath=None):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  #更新自己的设置
    plt.rcParams['pdf.fonttype'] = 42

    width = my_params['bar_width']
    colors = my_params['colors']
    hatchs = my_params['hatchs']

    fig, ax = plt.subplots()
    n = Y.shape[1]
    gap = 0

    ind = np.arange(n) - gap / 2  # the x locations for the groups
    pre_bottom = np.zeros(len(Y[0]))
    h_legends = []
    e_legends = []
    for i, y in enumerate(Y):
        leg1 = plt.bar(ind,
                       y,
                       width,
                       color=colors[i],
                       hatch=hatchs[i],
                       bottom=pre_bottom,
                       linewidth=params['lines.linewidth'],
                       edgecolor='white')
        leg2 = plt.bar(ind,
                       y,
                       width,
                       color='none',
                       bottom=pre_bottom,
                       lw=0.7,
                       edgecolor='black')
        h_legends.append(leg1)
        e_legends.append(leg2)
        pre_bottom += y

    ax.set_xticks(np.arange(n), xticks, rotation=0)
    ax.tick_params(axis='x', pad=5)
    ax.set_ylim(0, 100)

    legs = [(x, y) for x, y in zip(h_legends, e_legends)]
    plt.legend(legs,
               labels,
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
    # ax.spines[['right', 'top']].set_visible(False)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线
    ax.grid(axis='y')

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


if __name__ == '__main__':

    params = {
        'axes.labelsize': '11',
        'xtick.labelsize': '11',
        'ytick.labelsize': '11',
        'lines.linewidth': 1,
        'legend.fontsize': '11',
        'figure.figsize': '4, 2',
        'legend.loc': 'upper center',  #[]"upper right", "upper left"]
        'legend.frameon': False,
        'font.family': 'Arial',
        'font.serif': 'Arial',
    }

    my_params = {
        'ncol': 2,  # 图例列数
        'anchor': (0.5, 1.25),  # 图例位置
        'columnspacing': 2,  # 横向图例间距
        'labelspacing': 0.5,  # 纵向图例间距
        'handletextpad': 0.8,  # 文字距离
        'handleheight': 0.7,  # 图例高度
        'handlelength': 2,  # 图例宽度
        'bar_width': 0.25,
        'colors': [
            'C0',
            'C1',
            'C2',
            'C3',
        ],
        'hatchs': ['xx', '..', '**', '++'],
    }

    # Y = np.random.randint(0, 101, size=(2, 5))
    # Y = normalized_Y(Y) * 100

    # X = [100000, 500000, 1000000, 5000000, 10000000]
    # Y = [16.56,26.53,36.76,74.78,91.01]
    Y = [15.93, 28.98, 40.08, 78.92, 90.78]
    other_Y = [100 for _ in Y]
    Y = np.array([Y, other_Y])

    labels = ['retrieve', 'other']
    xticks = ['100K', '500K', '1M', '5M', '10M']
    xlabel = 'Edges'
    ylabel = 'Norm. Execute Time (%)'

    plot_simple_stack_bar(params,
                          my_params,
                          Y,
                          labels,
                          xlabel,
                          ylabel,
                          xticks,
                          figpath='exp1_kg_query.pdf')
