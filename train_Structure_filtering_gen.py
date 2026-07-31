import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from model import GeometryAwareGNN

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
FIGURES_DIR = OUTPUT_ROOT / "figures"

TRAIN_LIST_FILE = SPLITS_DIR / "train_generalization_2020_structure_filtering.txt"
CHECKPOINT_FILE = WEIGHTS_DIR / "latest_checkpoint.pth"

MAX_EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
AUXILIARY_WEIGHT = 0.5

plt.rcParams.update(
    {
        "font.size": 12,
        "figure.dpi": 300,
        "font.family": "sans-serif",
    }
)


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
                f"{len(missing)} graph files are missing. "
                f"Examples: {missing[:20]}"
            )

        print(
            "Number of available samples: "
            f"{len(self.valid_ids)}"
        )

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, index):
        pdb_id = self.valid_ids[index]
        graph_path = (
            self.data_dir / f"{pdb_id}.pt"
        )
        return torch.load(
            graph_path,
            weights_only=False,
        )


def masked_loss(prediction, target, criterion):
    mask = target > 0

    if mask.sum() == 0:
        return torch.tensor(
            0.0,
            device=prediction.device,
            requires_grad=True,
        )

    return criterion(
        prediction[mask],
        target[mask],
    )


def plot_final_results(
    history,
    all_train_losses,
    final_true,
    final_pred,
):
    def get_stats(data_list):
        if not data_list:
            return None, None, None

        minimum_length = min(
            len(values)
            for values in data_list
        )
        data_array = np.asarray(
            [
                values[:minimum_length]
                for values in data_list
            ]
        )

        return (
            range(1, minimum_length + 1),
            np.mean(data_array, axis=0),
            np.std(data_array, axis=0),
        )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs_loss, average_loss, _ = get_stats(
        all_train_losses
    )
    _, average_rp, _ = get_stats(
        history["rp"]
    )

    if average_loss is not None:
        figure, axis_loss = plt.subplots(
            figsize=(10, 6)
        )
        axis_loss.plot(
            epochs_loss,
            average_loss,
            color="tab:red",
            lw=2,
            label="Train Loss",
        )
        axis_loss.set_xlabel("Epochs")
        axis_loss.set_ylabel(
            "Loss",
            color="tab:red",
        )

        axis_rp = axis_loss.twinx()
        axis_rp.plot(
            epochs_loss,
            average_rp,
            color="tab:blue",
            lw=2,
            label="Validation Rp",
        )
        axis_rp.set_ylabel(
            "Pearson Rp",
            color="tab:blue",
        )

        plt.title(
            "Structure Filtering Generalization Learning Dynamics "
            "(5-Fold Average)"
        )
        plt.grid(
            axis="y",
            linestyle="--",
            alpha=0.3,
        )
        plt.savefig(
            FIGURES_DIR
            / "structure_filtering_generalization_learning_dynamics.png",
            bbox_inches="tight",
        )
        plt.close()

    plt.figure(figsize=(18, 5))
    metric_keys = ["rp", "rmse", "mae"]
    titles = ["Pearson Rp", "RMSE", "MAE"]
    colors = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
    ]

    for index, key in enumerate(metric_keys):
        plt.subplot(1, 3, index + 1)
        epochs, mean_value, std_value = (
            get_stats(history[key])
        )

        if mean_value is None:
            continue

        for fold_data in history[key]:
            plt.plot(
                range(1, len(fold_data) + 1),
                fold_data,
                alpha=0.1,
                color=colors[index],
            )

        plt.plot(
            epochs,
            mean_value,
            color=colors[index],
            lw=2.5,
            label="Mean",
        )
        plt.fill_between(
            epochs,
            mean_value - std_value,
            mean_value + std_value,
            color=colors[index],
            alpha=0.2,
            label="Plus or Minus 1 Std",
        )
        plt.title(
            titles[index],
            fontweight="bold",
        )
        plt.xlabel("Epochs")
        plt.legend(
            loc="best",
            fontsize=9,
        )
        plt.grid(
            linestyle="--",
            alpha=0.3,
        )

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR
        / "structure_filtering_generalization_cv_metrics.png",
        bbox_inches="tight",
    )
    plt.close()

    if len(final_true) > 1:
        plt.figure(figsize=(8, 8))
        sns.scatterplot(
            x=final_true,
            y=final_pred,
            alpha=0.4,
            color="#4CAF50",
            edgecolor="w",
        )
        plt.plot(
            [
                final_true.min(),
                final_true.max(),
            ],
            [
                final_true.min(),
                final_true.max(),
            ],
            "r--",
            lw=2,
        )
        rp_value = pearsonr(
            final_true,
            final_pred,
        )[0]
        plt.title(
            "Structure Filtering Generalization Peak Performance\n"
            f"Overall Rp: {rp_value:.3f}"
        )
        plt.xlabel("Experimental (pK)")
        plt.ylabel("Predicted (pK)")
        plt.grid(alpha=0.2)
        plt.savefig(
            FIGURES_DIR
            / "structure_filtering_generalization_correlation.png",
            bbox_inches="tight",
        )
        plt.close()


def train_cv():
    WEIGHTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if not TRAIN_LIST_FILE.exists():
        raise FileNotFoundError(
            "Training list not found: "
            f"{TRAIN_LIST_FILE}"
        )

    with open(
        TRAIN_LIST_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        all_train_ids = np.asarray(
            [
                line.strip().lower()
                for line in file
                if line.strip()
            ]
        )

    print("=" * 72)
    print("Experiment      : Structure Filtering Generalization")
    print(f"Graph directory : {DATA_DIR}")
    print(f"Training list   : {TRAIN_LIST_FILE}")
    print(f"Training samples: {len(all_train_ids)}")
    print(f"Output root     : {OUTPUT_ROOT}")
    print(f"Device          : {device}")
    print("=" * 72)

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    start_fold = 0
    start_epoch = 1
    history = {
        "rp": [],
        "rmse": [],
        "mae": [],
    }
    all_train_losses = []
    final_true_all = []
    final_pred_all = []
    fold_rp = []
    fold_rmse = []
    fold_mae = []
    fold_loss = []
    best_fold_rp = -1.0
    best_fold_predictions = []
    best_fold_labels = []
    checkpoint = None

    if CHECKPOINT_FILE.exists():
        print(
            "Checkpoint found. Restoring "
            "the previous training state."
        )
        checkpoint = torch.load(
            CHECKPOINT_FILE,
            weights_only=False,
        )

        start_fold = checkpoint["fold"]
        start_epoch = (
            checkpoint["epoch"] + 1
        )
        history = checkpoint["history"]
        all_train_losses = (
            checkpoint["all_train_losses"]
        )
        final_true_all = (
            checkpoint["final_true_all"]
        )
        final_pred_all = (
            checkpoint["final_pred_all"]
        )

        if start_epoch > MAX_EPOCHS:
            start_fold += 1
            start_epoch = 1
        else:
            best_fold_rp = (
                checkpoint["best_fold_rp"]
            )
            best_fold_predictions = (
                checkpoint["best_fold_preds"]
            )
            best_fold_labels = (
                checkpoint["best_fold_labels"]
            )
            current_metrics = (
                checkpoint[
                    "current_fold_metrics"
                ]
            )
            fold_rp = current_metrics["f_rp"]
            fold_rmse = (
                current_metrics["f_rmse"]
            )
            fold_mae = current_metrics["f_mae"]
            fold_loss = (
                current_metrics["f_loss"]
            )

    for fold, (
        train_indices,
        validation_indices,
    ) in enumerate(
        kfold.split(all_train_ids)
    ):
        if fold < start_fold:
            continue

        print(
            f"\nRunning fold {fold + 1}/5."
        )

        train_loader = DataLoader(
            PDBbindDataset(
                DATA_DIR,
                all_train_ids[train_indices],
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
        validation_loader = DataLoader(
            PDBbindDataset(
                DATA_DIR,
                all_train_ids[
                    validation_indices
                ],
            ),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )

        model = GeometryAwareGNN().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=1e-2,
        )
        scheduler = (
            torch.optim.lr_scheduler
            .ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=10,
            )
        )
        criterion = torch.nn.SmoothL1Loss()

        if (
            fold == start_fold
            and start_epoch > 1
            and checkpoint is not None
        ):
            model.load_state_dict(
                checkpoint[
                    "model_state_dict"
                ]
            )
            optimizer.load_state_dict(
                checkpoint[
                    "optimizer_state_dict"
                ]
            )
            scheduler.load_state_dict(
                checkpoint[
                    "scheduler_state_dict"
                ]
            )
        elif fold > start_fold:
            fold_rp = []
            fold_rmse = []
            fold_mae = []
            fold_loss = []
            best_fold_rp = -1.0
            best_fold_predictions = []
            best_fold_labels = []

        for epoch in range(
            1,
            MAX_EPOCHS + 1,
        ):
            if (
                fold == start_fold
                and epoch < start_epoch
            ):
                continue

            model.train()
            epoch_loss = 0.0
            progress_bar = tqdm(
                train_loader,
                desc=(
                    f"Fold {fold + 1} "
                    f"Epoch {epoch:03d}"
                ),
            )

            for batch in progress_bar:
                batch = batch.to(device)
                optimizer.zero_grad()

                (
                    affinity_prediction,
                    auxiliary_prediction,
                ) = model(batch)

                loss = masked_loss(
                    affinity_prediction.view(-1),
                    batch.y[:, 0],
                    criterion,
                )

                if auxiliary_prediction is not None:
                    loss = (
                        loss
                        + AUXILIARY_WEIGHT
                        * masked_loss(
                            auxiliary_prediction
                            .view(-1),
                            batch.y[:, 1],
                            criterion,
                        )
                    )

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                progress_bar.set_postfix(
                    {
                        "Loss": (
                            f"{loss.item():.4f}"
                        )
                    }
                )

            fold_loss.append(
                epoch_loss / len(train_loader)
            )

            model.eval()
            predictions = []
            labels = []

            with torch.no_grad():
                for batch in validation_loader:
                    batch = batch.to(device)
                    affinity_prediction, _ = (
                        model(batch)
                    )
                    mask = batch.y[:, 0] > 0

                    predictions.extend(
                        affinity_prediction
                        .view(-1)[mask]
                        .cpu()
                        .numpy()
                    )
                    labels.extend(
                        batch.y[:, 0][mask]
                        .cpu()
                        .numpy()
                    )

            predictions = np.asarray(
                predictions
            )
            labels = np.asarray(labels)

            rp_value = pearsonr(
                labels,
                predictions,
            )[0]
            rmse_value = np.sqrt(
                mean_squared_error(
                    labels,
                    predictions,
                )
            )
            mae_value = mean_absolute_error(
                labels,
                predictions,
            )

            fold_rp.append(rp_value)
            fold_rmse.append(rmse_value)
            fold_mae.append(mae_value)

            scheduler.step(rp_value)
            current_lr = (
                optimizer.param_groups[0]["lr"]
            )

            print(
                "Validation -> "
                f"Rp: {rp_value:.4f} | "
                f"RMSE: {rmse_value:.4f} | "
                f"MAE: {mae_value:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            if rp_value > best_fold_rp:
                best_fold_rp = rp_value
                torch.save(
                    model.state_dict(),
                    WEIGHTS_DIR
                    / (
                        "best_model_fold_"
                        f"{fold + 1}.pth"
                    ),
                )
                best_fold_predictions = (
                    predictions
                )
                best_fold_labels = labels

            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "scheduler_state_dict": (
                        scheduler.state_dict()
                    ),
                    "best_fold_rp": (
                        best_fold_rp
                    ),
                    "best_fold_preds": (
                        best_fold_predictions
                    ),
                    "best_fold_labels": (
                        best_fold_labels
                    ),
                    "history": history,
                    "all_train_losses": (
                        all_train_losses
                    ),
                    "final_true_all": (
                        final_true_all
                    ),
                    "final_pred_all": (
                        final_pred_all
                    ),
                    "current_fold_metrics": {
                        "f_rp": fold_rp,
                        "f_rmse": fold_rmse,
                        "f_mae": fold_mae,
                        "f_loss": fold_loss,
                    },
                },
                CHECKPOINT_FILE,
            )

        final_true_all.extend(
            best_fold_labels
        )
        final_pred_all.extend(
            best_fold_predictions
        )

        history["rp"].append(fold_rp)
        history["rmse"].append(fold_rmse)
        history["mae"].append(fold_mae)
        all_train_losses.append(fold_loss)

        plot_final_results(
            history,
            all_train_losses,
            np.asarray(final_true_all),
            np.asarray(final_pred_all),
        )

    print(
        "\nFive-fold cross-validation completed."
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision(
        "high"
    )
    train_cv()
