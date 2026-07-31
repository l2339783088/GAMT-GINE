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
from tqdm import tqdm

from model import GeometryAwareGNN

plt.rcParams.update({'font.size': 12, 'figure.dpi': 300, 'font.family': 'sans-serif'})


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = data_dir
        self.valid_ids = [pid.strip().lower() for pid in id_list if os.path.exists(os.path.join(data_dir, f"{pid.strip().lower()}.pt"))]
        print(f"Number of CASF-2016 generalization test samples loaded: {len(self.valid_ids)}")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pid = self.valid_ids[idx]
        pt_path = os.path.join(self.data_dir, f"{pid}.pt")
        return torch.load(pt_path, weights_only=False), pid


def evaluate_casf_2016_gen():
    DATA_DIR = "processed_data/graphs"
    TEST_LIST_FILE = "processed_data/splits/test_generalization_2016.txt"
    WEIGHTS_DIR = "weights_gen"
    NUM_FOLDS = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(TEST_LIST_FILE):
        raise FileNotFoundError(f"Test list not found: {TEST_LIST_FILE}")

    with open(TEST_LIST_FILE, 'r') as f:
        test_ids = [line.strip().lower() for line in f if line.strip()]

    test_dataset = PDBbindDataset(DATA_DIR, test_ids)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)

    print("\nLoading the best checkpoint weights from the five generalization folds in weights_gen for ensemble prediction...")
    models = []
    for fold in range(1, NUM_FOLDS + 1):
        weight_path = os.path.join(WEIGHTS_DIR, f"best_model_fold_{fold}.pth")
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"Weight file not found: {weight_path}")

        model = GeometryAwareGNN().to(DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.eval()
        models.append(model)
        print(f"Successfully loaded generalization weights for fold {fold}")

    all_preds = []
    all_labels = []
    all_pdb_ids = []

    print("\nStarting final prediction on the CASF-2016 temporal generalization test set...")
    with torch.no_grad():
        for batch_data, pdb_ids in tqdm(test_loader, desc="Testing 2016 Generalization"):
            batch_data = batch_data.to(DEVICE)

            fold_preds = []
            for model in models:
                p_aff, _ = model(batch_data)
                fold_preds.append(p_aff.view(-1).cpu().numpy())

            avg_preds = np.mean(fold_preds, axis=0)

            labels = batch_data.y[:, 0].cpu().numpy()

            mask = labels > 0

            all_preds.extend(avg_preds[mask])
            all_labels.extend(labels[mask])

            valid_pdb_ids = np.array(pdb_ids)[mask]
            all_pdb_ids.extend(valid_pdb_ids)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    rp = pearsonr(all_labels, all_preds)[0]
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))
    mae = mean_absolute_error(all_labels, all_preds)

    print("\n" + "="*55)
    print("Final CASF-2016 Temporal Generalization Test Results (GAMT-GINE)")
    print("="*55)
    print(f"   Pearson R_p : {rp:.4f}")
    print(f"   RMSE        : {rmse:.4f}")
    print(f"   MAE         : {mae:.4f}")
    print("="*55)

    os.makedirs("results", exist_ok=True)

    results_df = pd.DataFrame({
        'PDB_ID': all_pdb_ids,
        'Experimental_pK': all_labels,
        'Predicted_pK': all_preds
    })
    csv_path = "results/CASF2016_gen_predictions.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"Detailed prediction results have been saved to: {csv_path}")

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=all_labels, y=all_preds, alpha=0.6, color='#2196F3', edgecolor='w', s=60)

    min_val = min(all_labels.min(), all_preds.min()) - 0.5
    max_val = max(all_labels.max(), all_preds.max()) + 0.5
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal Fit (y=x)')

    plt.title(f'Temporal Generalization on CASF-2016\n$R_p$ = {rp:.3f} | RMSE = {rmse:.3f}', fontsize=14, fontweight='bold')
    plt.xlabel('Experimental Binding Affinity (pK)', fontsize=12)
    plt.ylabel('Predicted Binding Affinity (pK)', fontsize=12)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.grid(ls='--', alpha=0.4)
    plt.legend(loc='upper left')

    fig_path = "results/fig_CASF2016_gen_scatter.png"
    plt.savefig(fig_path, bbox_inches='tight')
    plt.close()
    print(f"The generalization test set scatter plot has been generated: {fig_path}")


if __name__ == "__main__":
    evaluate_casf_2016_gen()
