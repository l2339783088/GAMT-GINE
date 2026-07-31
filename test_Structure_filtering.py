import os
import torch
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

from model import GeometryAwareGNN

plt.rcParams.update({
    'font.size': 12,
    'figure.dpi': 300,
    'font.family': 'sans-serif'
})


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = data_dir
        self.valid_ids = [
            pid.strip().lower()
            for pid in id_list
            if os.path.exists(
                os.path.join(
                    data_dir,
                    f"{pid.strip().lower()}.pt"
                )
            )
        ]
        print(f"Number of test samples loaded: {len(self.valid_ids)}")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pid = self.valid_ids[idx]
        pt_path = os.path.join(self.data_dir, f"{pid}.pt")
        return torch.load(pt_path, weights_only=False), pid


def evaluate_casf_2013():
    DATA_DIR = "processed_data/structure_filtering_pipeline/graphs"
    TEST_LIST_FILE = (
        "processed_data/structure_filtering_pipeline/splits/"
        "test_baseline_2013_structure_filtering.txt"
    )
    WEIGHTS_DIR = (
        "outputs/filtering_comparison/structure_filtering/"
        "baseline/weights"
    )
    RESULTS_DIR = (
        "outputs/filtering_comparison/structure_filtering/"
        "baseline/test_results"
    )

    NUM_FOLDS = 5
    DEVICE = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    if not os.path.exists(TEST_LIST_FILE):
        raise FileNotFoundError(
            f"Test list not found: {TEST_LIST_FILE}"
        )

    with open(TEST_LIST_FILE, 'r', encoding='utf-8') as f:
        test_ids = [
            line.strip().lower()
            for line in f
            if line.strip()
        ]

    test_dataset = PDBbindDataset(DATA_DIR, test_ids)

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4
    )

    all_folds_preds = []
    true_labels = None
    all_pdb_ids = None

    print(
        "Starting fold-by-fold evaluation of the structure-filtered "
        "baseline model on CASF-2013."
    )

    for fold in range(1, NUM_FOLDS + 1):
        weight_path = os.path.join(
            WEIGHTS_DIR,
            f"best_model_fold_{fold}.pth"
        )

        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Weight file not found: {weight_path}"
            )

        model = GeometryAwareGNN().to(DEVICE)

        model.load_state_dict(
            torch.load(
                weight_path,
                map_location=DEVICE,
                weights_only=False
            )
        )

        model.eval()

        fold_preds = []
        current_labels = []
        current_pdb_ids = []

        with torch.no_grad():
            for batch_data, pdb_ids in test_loader:
                batch_data = batch_data.to(DEVICE)

                p_aff, _ = model(batch_data)

                labels = batch_data.y[:, 0].cpu().numpy()
                mask = labels > 0

                fold_preds.extend(
                    p_aff.view(-1)[mask].cpu().numpy()
                )

                if true_labels is None:
                    current_labels.extend(labels[mask])

                    valid_pdb_ids = np.array(pdb_ids)[mask]
                    current_pdb_ids.extend(valid_pdb_ids)

        if true_labels is None:
            true_labels = np.array(current_labels)
            all_pdb_ids = current_pdb_ids

        fold_preds = np.array(fold_preds)

        if len(fold_preds) != len(true_labels):
            raise RuntimeError(
                f"Fold {fold} prediction length mismatch: "
                f"{len(fold_preds)} predictions versus "
                f"{len(true_labels)} labels."
            )

        all_folds_preds.append(fold_preds)

        fold_rp = pearsonr(
            true_labels,
            fold_preds
        )[0]

        fold_rmse = np.sqrt(
            mean_squared_error(
                true_labels,
                fold_preds
            )
        )

        fold_mae = mean_absolute_error(
            true_labels,
            fold_preds
        )

        print(
            f"Fold {fold} | "
            f"Rp: {fold_rp:.4f} | "
            f"RMSE: {fold_rmse:.4f} | "
            f"MAE: {fold_mae:.4f}"
        )

    ensemble_preds = np.mean(
        all_folds_preds,
        axis=0
    )

    rp = pearsonr(
        true_labels,
        ensemble_preds
    )[0]

    rmse = np.sqrt(
        mean_squared_error(
            true_labels,
            ensemble_preds
        )
    )

    mae = mean_absolute_error(
        true_labels,
        ensemble_preds
    )

    print("\n" + "-" * 50)
    print("CASF-2013 Structure Filtering Ensemble Results")
    print("-" * 50)
    print(f"Pearson R_p : {rp:.4f}")
    print(f"RMSE        : {rmse:.4f}")
    print(f"MAE         : {mae:.4f}")
    print("-" * 50)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    results_df = pd.DataFrame({
        'PDB_ID': all_pdb_ids,
        'Experimental_pK': true_labels,
        'Predicted_pK': ensemble_preds
    })

    csv_path = os.path.join(
        RESULTS_DIR,
        "CASF2013_structure_filtering_predictions.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    print(
        f"Prediction results saved to: {csv_path}"
    )

    plt.figure(figsize=(7, 7))

    sns.scatterplot(
        x=true_labels,
        y=ensemble_preds,
        alpha=0.6,
        color='#2196F3',
        edgecolor='w',
        s=60
    )

    min_val = min(
        true_labels.min(),
        ensemble_preds.min()
    ) - 0.5

    max_val = max(
        true_labels.max(),
        ensemble_preds.max()
    ) + 0.5

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--',
        lw=2,
        label='Ideal Fit (y=x)'
    )

    plt.title(
        f'Performance on CASF-2013 (Structure Filtering)\n'
        f'$R_p$ = {rp:.3f} | RMSE = {rmse:.3f}',
        fontsize=14,
        fontweight='bold'
    )

    plt.xlabel(
        'Experimental Binding Affinity (pK)',
        fontsize=12
    )

    plt.ylabel(
        'Predicted Binding Affinity (pK)',
        fontsize=12
    )

    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.grid(ls='--', alpha=0.4)
    plt.legend(loc='upper left')

    fig_path = os.path.join(
        RESULTS_DIR,
        "fig_CASF2013_structure_filtering_scatter.png"
    )

    plt.savefig(
        fig_path,
        bbox_inches='tight'
    )

    plt.close()

    print(
        f"Test scatter plot saved to: {fig_path}"
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    evaluate_casf_2013()