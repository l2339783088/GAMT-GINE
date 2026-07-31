import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 14,
    'font.weight': 'bold',
    'axes.labelweight': 'bold',
    'axes.linewidth': 1.5,
    'figure.dpi': 300,
    'font.family': 'sans-serif'
})

models = ['GAMT-GINE\n(Full Model)', 'NoMultiTask', 'NoRBF', 'WithBN']

rp_data = [
    [0.7378, 0.7649, 0.7282, 0.7363, 0.7343],
    [0.7076, 0.7330, 0.7034, 0.7139, 0.7196],
    [0.6601, 0.6645, 0.6737, 0.6591, 0.6517],
    [0.6772, 0.7180, 0.7227, 0.7242, 0.6782]
]

rmse_data = [
    [1.5157, 1.4635, 1.5389, 1.5532, 1.5246],
    [1.5907, 1.5309, 1.5968, 1.5823, 1.5731],
    [1.6872, 1.6796, 1.6606, 1.7217, 1.7033],
    [1.6617, 1.5824, 1.5779, 1.5552, 1.6506]
]

mae_data = [
    [1.2168, 1.1815, 1.2172, 1.1933, 1.2049],
    [1.2449, 1.2228, 1.2459, 1.2314, 1.2379],
    [1.3208, 1.3011, 1.3269, 1.3663, 1.3235],
    [1.3109, 1.2663, 1.2742, 1.2399, 1.3074]
]


def get_stats(data):
    means = [np.mean(d) for d in data]
    stds = [np.std(d) for d in data]
    return means, stds


rp_means, rp_stds = get_stats(rp_data)
rmse_means, rmse_stds = get_stats(rmse_data)
mae_means, mae_stds = get_stats(mae_data)

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
x_pos = np.arange(len(models))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def plot_errorbar(ax, means, stds, title, y_label):
    bars = ax.bar(
        x_pos,
        means,
        yerr=stds,
        align='center',
        alpha=0.85,
        color=colors,
        edgecolor='black',
        capsize=8,
        width=0.6,
        error_kw={'linewidth': 1.5, 'capthick': 1.5}
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, rotation=15, ha='right', fontsize=12)
    ax.set_ylabel(y_label)
    ax.set_title(title, pad=15)

    y_min = min(means) - max(stds) - 0.03
    y_max = max(means) + max(stds) + 0.03
    ax.set_ylim([y_min, y_max])

    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)


plot_errorbar(
    axes[0],
    rp_means,
    rp_stds,
    'Ablation: Pearson $R_p$',
    'Pearson $R_p$'
)

plot_errorbar(
    axes[1],
    rmse_means,
    rmse_stds,
    'Ablation: RMSE',
    'RMSE'
)

plot_errorbar(
    axes[2],
    mae_means,
    mae_stds,
    'Ablation: MAE',
    'MAE'
)

plt.tight_layout()
plt.savefig(
    'results/fig_ablation_errorbar.png',
    bbox_inches='tight',
    dpi=300
)

print("\nThe ablation comparison figure with error bars has been generated.")
print("Please check fig_ablation_errorbar.png in the results directory.")
