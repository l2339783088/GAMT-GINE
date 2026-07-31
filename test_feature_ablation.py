import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
from tqdm import tqdm

from model import GeometryAwareGNN


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = data_dir
        self.valid_ids = [pid.strip().lower() for pid in id_list if os.path.exists(os.path.join(data_dir, f"{pid.strip().lower()}.pt"))]

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pid = self.valid_ids[idx]
        pt_path = os.path.join(self.data_dir, f"{pid}.pt")
        return torch.load(pt_path, weights_only=False)


def evaluate(model, loader, device, mask_type='none'):
    model.eval()
    preds_list, labels_list = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if mask_type == 'mask_node':
                batch.x = torch.zeros_like(batch.x)
            elif mask_type == 'mask_geometry':
                batch.edge_attr = torch.zeros_like(batch.edge_attr)

            p_aff, _ = model(batch)
            mask = batch.y[:, 0] > 0

            preds_list.extend(p_aff.squeeze()[mask].cpu().numpy())
            labels_list.extend(batch.y[:, 0][mask].cpu().numpy())

    preds = np.array(preds_list)
    labels = np.array(labels_list)

    rp = pearsonr(preds, labels)[0]
    rmse = np.sqrt(mean_squared_error(labels, preds))
    return rmse, rp


def run_5fold_ablation():
    DATA_DIR = "processed_data/graphs"
    TEST_DIR = "dataset/coreset_CASF-2013"
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(f"Test dataset directory not found: {TEST_DIR}")

    test_ids = [d.lower() for d in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, d))]
    print(f"Loaded CASF-2013 test set: {len(test_ids)} samples\n")
    test_loader = DataLoader(PDBbindDataset(DATA_DIR, test_ids), batch_size=32, shuffle=False, num_workers=4)

    records_rmse = {'Baseline': [], 'Mask_Node': [], 'Mask_Edge': []}
    records_rp = {'Baseline': [], 'Mask_Node': [], 'Mask_Edge': []}

    for fold in range(1, 6):
        weight_path = f"weights/best_model_fold_{fold}.pth"
        if not os.path.exists(weight_path):
            print(f"Skipping Fold {fold}. Weight file not found: {weight_path}")
            continue

        print(f"Evaluating Fold {fold}...")
        model = GeometryAwareGNN().to(DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))

        rmse_b, rp_b = evaluate(model, test_loader, DEVICE, 'none')
        rmse_n, rp_n = evaluate(model, test_loader, DEVICE, 'mask_node')
        rmse_e, rp_e = evaluate(model, test_loader, DEVICE, 'mask_geometry')

        records_rmse['Baseline'].append(rmse_b); records_rp['Baseline'].append(rp_b)
        records_rmse['Mask_Node'].append(rmse_n); records_rp['Mask_Node'].append(rp_n)
        records_rmse['Mask_Edge'].append(rmse_e); records_rp['Mask_Edge'].append(rp_e)

    stats = {}
    for key in records_rmse.keys():
        stats[key] = {
            'rmse_mean': np.mean(records_rmse[key]), 'rmse_std': np.std(records_rmse[key]),
            'rp_mean': np.mean(records_rp[key]), 'rp_std': np.std(records_rp[key])
        }

    print("\n" + "=" * 70)
    print(f"{'Experiment (5-Fold CV)':<25} | {'RMSE (Mean +/- Std)':<20} | {'Pearson Rp (Mean +/- Std)':<20}")
    print("-" * 70)
    for key, s in stats.items():
        print(f"{key:<25} | {s['rmse_mean']:.3f} +/- {s['rmse_std']:.3f} | {s['rp_mean']:.3f} +/- {s['rp_std']:.3f}")
    print("=" * 70)

    plt.rcParams.update({'font.size': 14, 'font.weight': 'bold', 'axes.linewidth': 1.5})

    labels = ['Baseline\n(Full Model)', 'Mask Node\n(No Atom Types)', 'Mask Edge\n(No 3D Geometry)']
    x = np.arange(len(labels))
    width = 0.35

    rmse_means = [stats['Baseline']['rmse_mean'], stats['Mask_Node']['rmse_mean'], stats['Mask_Edge']['rmse_mean']]
    rmse_stds = [stats['Baseline']['rmse_std'], stats['Mask_Node']['rmse_std'], stats['Mask_Edge']['rmse_std']]

    rp_means = [stats['Baseline']['rp_mean'], stats['Mask_Node']['rp_mean'], stats['Mask_Edge']['rp_mean']]
    rp_stds = [stats['Baseline']['rp_std'], stats['Mask_Node']['rp_std'], stats['Mask_Edge']['rp_std']]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    rects1 = ax1.bar(x - width/2, rmse_means, width, yerr=rmse_stds, capsize=5,
                     label='RMSE (Lower is better)', color='#d62728', edgecolor='black', linewidth=1.5, alpha=0.85)

    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width/2, rp_means, width, yerr=rp_stds, capsize=5,
                     label='Pearson $R_p$ (Higher is better)', color='#1f77b4', edgecolor='black', linewidth=1.5, alpha=0.85)

    ax1.set_ylabel('RMSE', color='#d62728', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Pearson $R_p$', color='#1f77b4', fontsize=16, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=13)

    ax1.set_ylim(0, max(rmse_means) + 1.5)
    ax2.set_ylim(0, 0.9)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax1.set_axisbelow(True)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False)

    plt.tight_layout()
    plt.savefig('results_5fold_ablation.png', bbox_inches='tight', dpi=300)
    print("\nThe five-fold ablation comparison figure with error bars has been generated.")
    print("Please check results_5fold_ablation.png.")


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    run_5fold_ablation()