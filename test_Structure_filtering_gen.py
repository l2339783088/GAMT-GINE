import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch_geometric.loader import DataLoader

from model import GeometryAwareGNN


plt.rcParams.update({
    'font.size': 12,
    'figure.dpi': 300,
    'font.family': 'sans-serif'
})

PROJECT_ROOT = Path(__file__).resolve().parent
PIPELINE_DIR = PROJECT_ROOT / "processed_data" / "structure_filtering_pipeline"
DATA_DIR = PIPELINE_DIR / "graphs"
SPLITS_DIR = PIPELINE_DIR / "splits"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "filtering_comparison"
    / "structure_filtering"
    / "generalization"
)
WEIGHTS_DIR = OUTPUT_ROOT / "weights"
RESULTS_DIR = OUTPUT_ROOT / "test_results"

TEST_LIST_FILE = SPLITS_DIR / "test_generalization_2016_structure_filtering.txt"

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
TEST_BATCH_SIZE = 32


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = Path(data_dir)
        requested_ids = [
            str(pdb_id).strip().lower()
            for pdb_id in id_list
            if str(pdb_id).strip()
        ]

        self.valid_ids = [
            pdb_id
            for pdb_id in requested_ids
            if (
                self.data_dir
                / f"{pdb_id}.pt"
            ).exists()
        ]

        missing = sorted(
            set(requested_ids)
            - set(self.valid_ids)
        )
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} test graph files are missing. "
                f"Examples: {missing[:20]}"
            )

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, index):
        pdb_id = self.valid_ids[index]
        graph_path = (
            self.data_dir / f"{pdb_id}.pt"
        )
        graph = torch.load(
            graph_path,
            weights_only=False,
        )
        return graph, pdb_id


def evaluate_ensemble():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not TEST_LIST_FILE.exists():
        raise FileNotFoundError(
            "Test list not found: "
            f"{TEST_LIST_FILE}"
        )

    with open(
        TEST_LIST_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        test_ids = [
            line.strip().lower()
            for line in file
            if line.strip()
        ]

    test_loader = DataLoader(
        PDBbindDataset(
            DATA_DIR,
            test_ids,
        ),
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    print("=" * 72)
    print("Evaluation      : Structure Filtering on CASF-2016")
    print(f"Graph directory: {DATA_DIR}")
    print(f"Test list      : {TEST_LIST_FILE}")
    print(f"Test samples   : {len(test_ids)}")
    print(f"Weights        : {WEIGHTS_DIR}")
    print(f"Device         : {DEVICE}")
    print("=" * 72)

    all_fold_predictions = []
    true_labels = None
    ordered_pdb_ids = None
    fold_metric_rows = []

    for fold in range(1, 6):
        model_path = (
            WEIGHTS_DIR
            / f"best_model_fold_{fold}.pth"
        )
        if not model_path.exists():
            raise FileNotFoundError(
                "Model weight not found: "
                f"{model_path}"
            )

        model = GeometryAwareGNN().to(DEVICE)
        model.load_state_dict(
            torch.load(
                model_path,
                map_location=DEVICE,
                weights_only=False,
            )
        )
        model.eval()

        fold_predictions = []
        current_labels = []
        current_pdb_ids = []

        with torch.no_grad():
            for batch_data, pdb_ids in test_loader:
                batch_data = batch_data.to(
                    DEVICE
                )
                (
                    affinity_prediction,
                    _,
                ) = model(batch_data)

                labels = (
                    batch_data.y[:, 0]
                    .view(-1)
                    .cpu()
                    .numpy()
                )
                prediction = (
                    affinity_prediction
                    .view(-1)
                    .cpu()
                    .numpy()
                )
                mask = labels > 0

                fold_predictions.extend(
                    prediction[mask]
                )

                if true_labels is None:
                    current_labels.extend(
                        labels[mask]
                    )
                    pdb_array = np.asarray(
                        list(pdb_ids)
                    )
                    current_pdb_ids.extend(
                        pdb_array[mask].tolist()
                    )

        fold_predictions = np.asarray(
            fold_predictions
        )

        if true_labels is None:
            true_labels = np.asarray(
                current_labels
            )
            ordered_pdb_ids = (
                current_pdb_ids
            )

        if (
            len(fold_predictions)
            != len(true_labels)
        ):
            raise RuntimeError(
                f"Fold {fold} prediction length mismatch."
            )

        all_fold_predictions.append(
            fold_predictions
        )

        fold_rp = pearsonr(
            true_labels,
            fold_predictions,
        )[0]
        fold_rmse = np.sqrt(
            mean_squared_error(
                true_labels,
                fold_predictions,
            )
        )
        fold_mae = mean_absolute_error(
            true_labels,
            fold_predictions,
        )

        fold_metric_rows.append(
            {
                "Fold": fold,
                "Pearson_Rp": fold_rp,
                "RMSE": fold_rmse,
                "MAE": fold_mae,
            }
        )

        print(
            f"Fold {fold} -> "
            f"Rp={fold_rp:.4f} | "
            f"RMSE={fold_rmse:.4f} | "
            f"MAE={fold_mae:.4f}"
        )

    prediction_matrix = np.vstack(
        all_fold_predictions
    )
    ensemble_predictions = np.mean(
        prediction_matrix,
        axis=0,
    )
    prediction_std = np.std(
        prediction_matrix,
        axis=0,
    )

    ensemble_rp = pearsonr(
        true_labels,
        ensemble_predictions,
    )[0]
    ensemble_rmse = np.sqrt(
        mean_squared_error(
            true_labels,
            ensemble_predictions,
        )
    )
    ensemble_mae = mean_absolute_error(
        true_labels,
        ensemble_predictions,
    )

    print("-" * 72)
    print(
        f"Ensemble Rp   : {ensemble_rp:.4f}"
    )
    print(
        f"Ensemble RMSE : {ensemble_rmse:.4f}"
    )
    print(
        f"Ensemble MAE  : {ensemble_mae:.4f}"
    )
    print("-" * 72)

    fold_metrics_path = (
        RESULTS_DIR
        / "structure_filtering_casf2016_fold_metrics.csv"
    )
    with open(
        fold_metrics_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Fold",
                "Pearson_Rp",
                "RMSE",
                "MAE",
            ],
        )
        writer.writeheader()
        writer.writerows(fold_metric_rows)

    prediction_path = (
        RESULTS_DIR
        / "structure_filtering_casf2016_predictions.csv"
    )
    prediction_fieldnames = [
        "PDB_ID",
        "Experimental_pK",
        *[
            f"Fold_{fold}_Prediction"
            for fold in range(1, 6)
        ],
        "Ensemble_Prediction",
        "Prediction_SD",
    ]

    with open(
        prediction_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=prediction_fieldnames,
        )
        writer.writeheader()

        for index, pdb_id in enumerate(
            ordered_pdb_ids
        ):
            row = {
                "PDB_ID": pdb_id,
                "Experimental_pK": (
                    true_labels[index]
                ),
                "Ensemble_Prediction": (
                    ensemble_predictions[index]
                ),
                "Prediction_SD": (
                    prediction_std[index]
                ),
            }
            for fold in range(1, 6):
                row[
                    f"Fold_{fold}_Prediction"
                ] = prediction_matrix[
                    fold - 1,
                    index,
                ]
            writer.writerow(row)

    summary_path = (
        RESULTS_DIR
        / "structure_filtering_casf2016_ensemble_metrics.txt"
    )
    summary_path.write_text(
        "\n".join(
            [
                "Evaluation: Structure Filtering on CASF-2016",
                f"Test_N: {len(true_labels)}",
                f"Pearson_Rp: {ensemble_rp:.6f}",
                f"RMSE: {ensemble_rmse:.6f}",
                f"MAE: {ensemble_mae:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    plt.figure(figsize=(7, 7))

    sns.scatterplot(
        x=true_labels,
        y=ensemble_predictions,
        alpha=0.6,
        color='#2196F3',
        edgecolor='w',
        s=60
    )

    min_val = min(
        true_labels.min(),
        ensemble_predictions.min()
    ) - 0.5

    max_val = max(
        true_labels.max(),
        ensemble_predictions.max()
    ) + 0.5

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--',
        lw=2,
        label='Ideal Fit (y=x)'
    )

    plt.title(
        f'Performance on CASF-2016 (Structure Filtering)\n'
        f'$R_p$ = {ensemble_rp:.3f} | '
        f'RMSE = {ensemble_rmse:.3f}',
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

    fig_path = (
        RESULTS_DIR
        / "fig_CASF2016_structure_filtering_scatter.png"
    )

    plt.savefig(
        fig_path,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Predictions saved to: {prediction_path}")
    print(f"Metrics saved to: {summary_path}")
    print(f"Test scatter plot saved to: {fig_path}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision(
        "high"
    )
    evaluate_ensemble()