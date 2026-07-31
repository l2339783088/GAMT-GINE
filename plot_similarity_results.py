import os
import math
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import GeometryAwareGNN


                                                              
                                                               
                                                              
plt.rcParams.update(
    {
        "font.size": 14,
        "figure.dpi": 300,
        "font.family": "sans-serif",
    }
)


                                                              
                               
                                                              
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = "processed_data/graphs"
TEST_LIST_FILE = (
    "processed_data/splits/"
    "test_generalization_2016.txt"
)
SAVE_DIR = "saved_models/similarity_5fold"

RATIOS = [0, 10, 20, 30, 40, 50]
FOLDS = [1, 2, 3, 4, 5]

BATCH_SIZE = 32
NUM_WORKERS = 4

                                                            
                                                     
                                                                   
USE_AMP = True

BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 20260727

OUTPUT_PNG = "fig7_similarity_5model_ensemble.png"


                                                              
            
                                                              
class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = data_dir
        self.valid_ids = [
            pid.strip().lower()
            for pid in id_list
            if os.path.exists(
                os.path.join(
                    data_dir,
                    f"{pid.strip().lower()}.pt",
                )
            )
        ]

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pdb_id = self.valid_ids[idx]
        graph_path = os.path.join(
            self.data_dir,
            f"{pdb_id}.pt",
        )
        return torch.load(
            graph_path,
            weights_only=False,
        )


                                                              
                       
                                                              
def load_state_dict(model_path):
    payload = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if isinstance(payload, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "model",
        ]:
            nested = payload.get(key)
            if isinstance(nested, dict):
                return nested

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Unsupported checkpoint format: {model_path}"
        )

    return payload


                                                              
                              
                                                              
def predict_one_model(model_path, test_loader):
    model = GeometryAwareGNN().to(DEVICE)
    model.load_state_dict(
        load_state_dict(model_path)
    )
    model.eval()

    predictions = []
    labels = []

    amp_enabled = (
        USE_AMP
        and DEVICE.type == "cuda"
    )

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(
                DEVICE,
                non_blocking=True,
            )

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=amp_enabled,
            ):
                predicted_affinity, _ = model(batch)

            predicted_affinity = (
                predicted_affinity
                .reshape(-1)
            )
            true_affinity = (
                batch.y[:, 0]
                .reshape(-1)
            )

            valid_mask = true_affinity > 0

            predictions.extend(
                predicted_affinity[
                    valid_mask
                ]
                .detach()
                .cpu()
                .float()
                .numpy()
                .tolist()
            )

            labels.extend(
                true_affinity[
                    valid_mask
                ]
                .detach()
                .cpu()
                .float()
                .numpy()
                .tolist()
            )

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return (
        np.asarray(
            predictions,
            dtype=np.float64,
        ),
        np.asarray(
            labels,
            dtype=np.float64,
        ),
    )


                                                              
                              
                                                              
def calculate_metrics(labels, predictions):
    if len(labels) != len(predictions):
        raise RuntimeError(
            "Labels and predictions have different lengths."
        )

    if len(labels) < 2:
        raise RuntimeError(
            "At least two valid test samples are required."
        )

    rp = pearsonr(
        labels,
        predictions,
    )[0]

    rmse = math.sqrt(
        mean_squared_error(
            labels,
            predictions,
        )
    )

    return float(rp), float(rmse)


                                                              
                                                 
                                                              
def bootstrap_confidence_intervals(
    labels,
    ensemble_predictions,
):
    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    sample_count = len(labels)

    bootstrap_rp = {
        ratio: np.empty(
            BOOTSTRAP_N,
            dtype=np.float64,
        )
        for ratio in RATIOS
    }

    bootstrap_rmse = {
        ratio: np.empty(
            BOOTSTRAP_N,
            dtype=np.float64,
        )
        for ratio in RATIOS
    }

    print(
        f"\nRunning {BOOTSTRAP_N} "
        "complex-level bootstrap resamples..."
    )

    for iteration in range(BOOTSTRAP_N):
        sampled_indices = rng.integers(
            0,
            sample_count,
            size=sample_count,
        )

        sampled_labels = labels[
            sampled_indices
        ]

        for ratio in RATIOS:
            sampled_predictions = (
                ensemble_predictions[ratio][
                    sampled_indices
                ]
            )

            rp, rmse = calculate_metrics(
                sampled_labels,
                sampled_predictions,
            )

            bootstrap_rp[ratio][
                iteration
            ] = rp

            bootstrap_rmse[ratio][
                iteration
            ] = rmse

        if (
            (iteration + 1) % 500 == 0
            or iteration + 1 == BOOTSTRAP_N
        ):
            print(
                "  Bootstrap progress: "
                f"{iteration + 1}/{BOOTSTRAP_N}"
            )

    rp_intervals = {}
    rmse_intervals = {}

    for ratio in RATIOS:
        rp_intervals[ratio] = (
            float(
                np.quantile(
                    bootstrap_rp[ratio],
                    0.025,
                )
            ),
            float(
                np.quantile(
                    bootstrap_rp[ratio],
                    0.975,
                )
            ),
        )

        rmse_intervals[ratio] = (
            float(
                np.quantile(
                    bootstrap_rmse[ratio],
                    0.025,
                )
            ),
            float(
                np.quantile(
                    bootstrap_rmse[ratio],
                    0.975,
                )
            ),
        )

    return rp_intervals, rmse_intervals


                                                              
                                                        
                                                              
def evaluate_models():
    if not os.path.exists(TEST_LIST_FILE):
        raise FileNotFoundError(
            f"Test list not found: {TEST_LIST_FILE}"
        )

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Graph directory not found: {DATA_DIR}"
        )

    if not os.path.isdir(SAVE_DIR):
        raise FileNotFoundError(
            f"Weight directory not found: {SAVE_DIR}"
        )

    with open(
        TEST_LIST_FILE,
        "r",
        encoding="utf-8",
    ) as handle:
        test_ids = [
            line.strip().lower()
            for line in handle
            if line.strip()
        ]

    test_dataset = PDBbindDataset(
        DATA_DIR,
        test_ids,
    )

    if len(test_dataset) == 0:
        raise RuntimeError(
            "No valid CASF-2016 graph files were found."
        )

    if len(test_dataset) != len(test_ids):
        missing_count = (
            len(test_ids)
            - len(test_dataset)
        )
        print(
            "Warning: "
            f"{missing_count} test graph files are missing."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    print("=" * 72)
    print("Structural-similarity evaluation")
    print("=" * 72)
    print(f"Device      : {DEVICE}")
    print(f"AMP enabled : {USE_AMP and DEVICE.type == 'cuda'}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Graph dir   : {DATA_DIR}")
    print(f"Weight dir  : {SAVE_DIR}")
    print("=" * 72)

    true_labels = None
    ensemble_predictions = {}

    print(
        "\nEvaluating 30 checkpoints "
        "and constructing five-model ensembles..."
    )

    for ratio in RATIOS:
        fold_predictions = []

        for fold in FOLDS:
            model_path = os.path.join(
                SAVE_DIR,
                (
                    f"best_model_sim_{ratio}"
                    f"pct_fold_{fold}.pth"
                ),
            )

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Checkpoint not found: {model_path}"
                )

            print(
                f"  Similarity {ratio:>2}% | "
                f"model {fold}/5"
            )

            predictions, labels = (
                predict_one_model(
                    model_path,
                    test_loader,
                )
            )

            if true_labels is None:
                true_labels = labels
            else:
                if len(labels) != len(
                    true_labels
                ):
                    raise RuntimeError(
                        "The number of valid test labels "
                        "changed between model evaluations."
                    )

                if not np.allclose(
                    labels,
                    true_labels,
                    atol=1e-6,
                    rtol=0.0,
                ):
                    raise RuntimeError(
                        "Test labels changed between "
                        "model evaluations."
                    )

            if fold_predictions:
                if len(predictions) != len(
                    fold_predictions[0]
                ):
                    raise RuntimeError(
                        "Prediction length changed "
                        "between the five models."
                    )

            fold_predictions.append(
                predictions
            )

        prediction_matrix = np.vstack(
            fold_predictions
        )

                                
                                                               
        ensemble_predictions[ratio] = (
            prediction_matrix.mean(axis=0)
        )

    if true_labels is None:
        raise RuntimeError(
            "No predictions were generated."
        )

    results_rp = []
    results_rmse = []

    print("\nFive-model ensemble metrics:")

    for ratio in RATIOS:
        rp, rmse = calculate_metrics(
            true_labels,
            ensemble_predictions[ratio],
        )

        results_rp.append(rp)
        results_rmse.append(rmse)

        print(
            f"  {ratio:>2}% | "
            f"Rp = {rp:.6f} | "
            f"RMSE = {rmse:.6f}"
        )

    (
        rp_intervals,
        rmse_intervals,
    ) = bootstrap_confidence_intervals(
        true_labels,
        ensemble_predictions,
    )

    return (
        results_rp,
        results_rmse,
        rp_intervals,
        rmse_intervals,
    )


                                                              
                                         
                                                              
def plot_results(
    results_rp,
    results_rmse,
    rp_intervals,
    rmse_intervals,
):
    x_positions = np.arange(
        len(RATIOS),
        dtype=float,
    )
    x_labels = [
        f"{ratio}%"
        for ratio in RATIOS
    ]

    rp_values = np.asarray(
        results_rp,
        dtype=np.float64,
    )
    rmse_values = np.asarray(
        results_rmse,
        dtype=np.float64,
    )

    rp_lower = np.asarray(
        [
            rp_intervals[ratio][0]
            for ratio in RATIOS
        ],
        dtype=np.float64,
    )
    rp_upper = np.asarray(
        [
            rp_intervals[ratio][1]
            for ratio in RATIOS
        ],
        dtype=np.float64,
    )

    rmse_lower = np.asarray(
        [
            rmse_intervals[ratio][0]
            for ratio in RATIOS
        ],
        dtype=np.float64,
    )
    rmse_upper = np.asarray(
        [
            rmse_intervals[ratio][1]
            for ratio in RATIOS
        ],
        dtype=np.float64,
    )

    rp_yerr = np.vstack(
        [
            rp_values - rp_lower,
            rp_upper - rp_values,
        ]
    )

    rmse_yerr = np.vstack(
        [
            rmse_values - rmse_lower,
            rmse_upper - rmse_values,
        ]
    )

    fig, ax1 = plt.subplots(
        figsize=(9, 6)
    )

    color1 = "#D62728"
    color2 = "#1F77B4"

    ax1.set_xlabel(
        "Proportion of Similar Samples in Training Set",
        fontsize=14,
        fontweight="bold",
    )

    ax1.set_ylabel(
        "Pearson Correlation ($R_p$)",
        color=color1,
        fontsize=14,
        fontweight="bold",
    )

    line1 = ax1.errorbar(
        x_positions,
        rp_values,
        yerr=rp_yerr,
        marker="o",
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.5,
        color=color1,
        linewidth=3,
        linestyle="-",
        capsize=4,
        capthick=1.4,
        elinewidth=1.4,
        label=(
            "Pearson $R_p$ "
            "(5-Model Ensemble)"
        ),
    )

    ax1.tick_params(
        axis="y",
        labelcolor=color1,
    )

    rp_margin = max(
        0.03,
        0.08 * (
            float(rp_upper.max())
            - float(rp_lower.min())
        ),
    )

    ax1.set_ylim(
        float(rp_lower.min()) - rp_margin,
        float(rp_upper.max()) + rp_margin,
    )

    ax2 = ax1.twinx()

    ax2.set_ylabel(
        "RMSE (pK units)",
        color=color2,
        fontsize=14,
        fontweight="bold",
    )

    line2 = ax2.errorbar(
        x_positions,
        rmse_values,
        yerr=rmse_yerr,
        marker="s",
        markersize=9,
        markeredgecolor="white",
        markeredgewidth=1.5,
        color=color2,
        linewidth=3,
        linestyle="--",
        capsize=4,
        capthick=1.4,
        elinewidth=1.4,
        label=(
            "RMSE "
            "(5-Model Ensemble)"
        ),
    )

    ax2.tick_params(
        axis="y",
        labelcolor=color2,
    )

    rmse_margin = max(
        0.05,
        0.08 * (
            float(rmse_upper.max())
            - float(rmse_lower.min())
        ),
    )

    ax2.set_ylim(
        float(rmse_lower.min())
        - rmse_margin,
        float(rmse_upper.max())
        + rmse_margin,
    )

    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels)

                                         
                                                      
    legend_lines = [
        line1.lines[0],
        line2.lines[0],
    ]
    legend_labels = [
        line1.get_label(),
        line2.get_label(),
    ]

    ax1.legend(
        legend_lines,
        legend_labels,
        loc="upper left",
        frameon=True,
        fontsize=11,
        shadow=True,
    )

    ax1.grid(
        True,
        linestyle=":",
        alpha=0.7,
    )

    plt.title(
        (
            "Impact of Training-Set Structural "
            "Similarity on Generalization"
        ),
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    fig.tight_layout()

    plt.savefig(
        OUTPUT_PNG,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nFigure saved to: {OUTPUT_PNG}"
    )


                                                              
          
                                                              
def main():
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    (
        results_rp,
        results_rmse,
        rp_intervals,
        rmse_intervals,
    ) = evaluate_models()

    plot_results(
        results_rp,
        results_rmse,
        rp_intervals,
        rmse_intervals,
    )


if __name__ == "__main__":
    main()