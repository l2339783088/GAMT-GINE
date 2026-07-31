import os
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error

from model import GeometryAwareGNN
from model_ablation import GNN_NoRBF, GNN_WithBN

ABLATION_MODES = [
    "NoRBF",
    "WithBN",
    "NoMultiTask"
]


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

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        return torch.load(
            os.path.join(
                self.data_dir,
                f"{self.valid_ids[idx]}.pt"
            ),
            weights_only=False
        )


DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

DATA_DIR = "processed_data/graphs"
TEST_LIST_FILE = "processed_data/splits/test_baseline_2013.txt"


def get_model_class(ablation_mode):
    if ablation_mode == "NoRBF":
        return GNN_NoRBF

    if ablation_mode == "WithBN":
        return GNN_WithBN

    if ablation_mode == "NoMultiTask":
        return GeometryAwareGNN

    raise ValueError(
        f"Unknown ablation mode: {ablation_mode}"
    )


def evaluate_single_ablation(
    ablation_mode,
    test_loader
):
    weights_dir = os.path.join(
        "ablation_results",
        ablation_mode
    )

    all_folds_preds = []
    true_pks = None

    print(
        f"\nStarting five-fold ensemble evaluation "
        f"for ablation mode [{ablation_mode}]..."
    )

    model_class = get_model_class(ablation_mode)

    for fold in range(1, 6):
        checkpoint_path = os.path.join(
            weights_dir,
            f"best_model_fold_{fold}.pth"
        )

        if not os.path.exists(checkpoint_path):
            print(
                f"Warning: Weight file for fold {fold} "
                f"was not found: {checkpoint_path}. "
                f"This fold will be skipped."
            )
            continue

        model = model_class().to(DEVICE)

        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=False
            )
        )

        model.eval()

        fold_preds = []
        current_true_pks = []

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(DEVICE)

                p_aff, _ = model(batch)
                mask = batch.y[:, 0] > 0

                fold_preds.extend(
                    p_aff.view(-1)[mask]
                    .cpu()
                    .numpy()
                )

                if true_pks is None:
                    current_true_pks.extend(
                        batch.y[:, 0][mask]
                        .cpu()
                        .numpy()
                    )

        if true_pks is None:
            true_pks = np.array(current_true_pks)

        fold_preds = np.array(fold_preds)
        all_folds_preds.append(fold_preds)

        fold_rp, _ = pearsonr(
            true_pks,
            fold_preds
        )

        fold_rmse = np.sqrt(
            mean_squared_error(
                true_pks,
                fold_preds
            )
        )

        fold_mae = mean_absolute_error(
            true_pks,
            fold_preds
        )

        print(
            f"Fold {fold} completed | "
            f"Rp: {fold_rp:.4f} | "
            f"RMSE: {fold_rmse:.4f} | "
            f"MAE: {fold_mae:.4f}"
        )

    if not all_folds_preds:
        raise RuntimeError(
            f"No model was successfully loaded for "
            f"ablation mode {ablation_mode}. "
            f"Please check the weight directory."
        )

    ensemble_preds = np.mean(
        all_folds_preds,
        axis=0
    )

    final_rp, _ = pearsonr(
        true_pks,
        ensemble_preds
    )

    final_rmse = np.sqrt(
        mean_squared_error(
            true_pks,
            ensemble_preds
        )
    )

    final_mae = mean_absolute_error(
        true_pks,
        ensemble_preds
    )

    print("\n" + "=" * 55)
    print(
        f"CASF-2013 Five-Fold Ensemble Results "
        f"({ablation_mode})"
    )
    print("-" * 55)
    print(
        f"Number of ensemble models : "
        f"{len(all_folds_preds)}"
    )
    print(
        f"Number of valid samples   : "
        f"{len(true_pks)}"
    )
    print(f"Pearson Rp               : {final_rp:.4f}")
    print(f"RMSE                     : {final_rmse:.4f}")
    print(f"MAE                      : {final_mae:.4f}")
    print("=" * 55)

    return {
        "mode": ablation_mode,
        "models": len(all_folds_preds),
        "samples": len(true_pks),
        "rp": final_rp,
        "rmse": final_rmse,
        "mae": final_mae
    }


def evaluate_all_ablations():
    print(
        f"Reading the CASF-2013 test list from "
        f"{TEST_LIST_FILE}..."
    )

    if not os.path.exists(TEST_LIST_FILE):
        raise FileNotFoundError(
            f"Test list not found: {TEST_LIST_FILE}"
        )

    with open(TEST_LIST_FILE, 'r') as f:
        test_ids = [
            line.strip().lower()
            for line in f
            if line.strip()
        ]

    test_dataset = PDBbindDataset(
        DATA_DIR,
        test_ids
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    print(
        f"Number of available test samples: "
        f"{len(test_dataset)}"
    )

    final_results = []

    for experiment_index, ablation_mode in enumerate(
        ABLATION_MODES,
        start=1
    ):
        print("\n" + "=" * 65)
        print(
            f"Ablation evaluation "
            f"{experiment_index}/{len(ABLATION_MODES)}: "
            f"{ablation_mode}"
        )
        print("=" * 65)

        result = evaluate_single_ablation(
            ablation_mode,
            test_loader
        )

        final_results.append(result)

    print("\n" + "=" * 75)
    print("Summary of All Ablation Experiments")
    print("=" * 75)
    print(
        f"{'Mode':<15}"
        f"{'Models':>10}"
        f"{'Samples':>10}"
        f"{'Rp':>12}"
        f"{'RMSE':>12}"
        f"{'MAE':>12}"
    )
    print("-" * 75)

    for result in final_results:
        print(
            f"{result['mode']:<15}"
            f"{result['models']:>10}"
            f"{result['samples']:>10}"
            f"{result['rp']:>12.4f}"
            f"{result['rmse']:>12.4f}"
            f"{result['mae']:>12.4f}"
        )

    print("=" * 75)


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    evaluate_all_ablations()