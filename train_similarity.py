import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

from model import GeometryAwareGNN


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

        if not hasattr(self, 'printed'):
            print("Data directory located successfully.")
            self.printed = True

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pid = self.valid_ids[idx]
        pt_path = os.path.join(
            self.data_dir,
            f"{pid}.pt"
        )
        return torch.load(
            pt_path,
            weights_only=False
        )


DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

DATA_DIR = "processed_data/graphs"
SPLITS_DIR = "processed_data/splits/similarity_experiments"
SAVE_DIR = "saved_models/similarity_5fold"

BATCH_SIZE = 16
LR = 1e-4
MAX_EPOCHS = 100
N_SPLITS = 5

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)


def masked_loss(pred, target, criterion):
    mask = target > 0

    if mask.sum() == 0:
        return torch.tensor(
            0.0,
            device=pred.device,
            requires_grad=True
        )

    return criterion(
        pred[mask],
        target[mask]
    )


def train_5fold_similarity_models():
    ratios = [0, 10, 20, 30, 40, 50]

    kf = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=42
    )

    for ratio in ratios:
        print("\n" + "=" * 60)
        print(
            f"Processing similarity ratio {ratio}% "
            f"with {N_SPLITS}-fold cross-validation"
        )
        print("=" * 60)

        list_file = os.path.join(
            SPLITS_DIR,
            f"train_sim_{ratio}pct.txt"
        )

        with open(list_file, 'r') as f:
            all_ids = np.array([
                line.strip().lower()
                for line in f
                if line.strip()
            ])

        for fold, (train_idx, val_idx) in enumerate(
            kf.split(all_ids)
        ):
            best_model_path = os.path.join(
                SAVE_DIR,
                f"best_model_sim_{ratio}pct_fold_{fold + 1}.pth"
            )

            if os.path.exists(best_model_path):
                print(
                    f"Existing weight file found. "
                    f"Skipping {ratio}% - Fold {fold + 1}"
                )
                continue

            print(
                f"\nStarting training for {ratio}% - "
                f"Fold {fold + 1}/{N_SPLITS}..."
            )

            train_ids = all_ids[train_idx]
            val_ids = all_ids[val_idx]

            train_dataset = PDBbindDataset(
                DATA_DIR,
                train_ids
            )

            val_dataset = PDBbindDataset(
                DATA_DIR,
                val_ids
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True
            )

            model = GeometryAwareGNN().to(DEVICE)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=1e-2
            )

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=10
            )

            criterion = torch.nn.SmoothL1Loss()

            best_rp = -1.0

            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                e_loss = 0

                pbar = tqdm(
                    train_loader,
                    desc=(
                        f"[{ratio}%|Fold {fold + 1}] "
                        f"Epoch {epoch:03d}"
                    ),
                    leave=False
                )

                for batch in pbar:
                    batch = batch.to(DEVICE)
                    optimizer.zero_grad()

                    p_aff, p_aux = model(batch)

                    loss = masked_loss(
                        p_aff.squeeze(),
                        batch.y[:, 0],
                        criterion
                    )

                    if p_aux is not None:
                        loss = loss + 0.5 * masked_loss(
                            p_aux.squeeze(),
                            batch.y[:, 1],
                            criterion
                        )

                    loss.backward()
                    optimizer.step()
                    e_loss += loss.item()

                    pbar.set_postfix({
                        'Loss': f"{loss.item():.4f}"
                    })

                model.eval()
                preds_list = []
                labels_list = []

                with torch.no_grad():
                    for batch in val_loader:
                        batch = batch.to(DEVICE)

                        p_aff, _ = model(batch)
                        mask = batch.y[:, 0] > 0

                        preds_list.extend(
                            p_aff.squeeze()[mask]
                            .cpu()
                            .numpy()
                        )

                        labels_list.extend(
                            batch.y[:, 0][mask]
                            .cpu()
                            .numpy()
                        )

                preds_list = np.array(preds_list)
                labels_list = np.array(labels_list)

                r = pearsonr(
                    preds_list,
                    labels_list
                )[0]

                rmse = np.sqrt(
                    mean_squared_error(
                        labels_list,
                        preds_list
                    )
                )

                scheduler.step(r)
                current_lr = optimizer.param_groups[0]['lr']

                if epoch % 10 == 0 or r > best_rp:
                    mark = "BEST" if r > best_rp else ""

                    print(
                        f"   Epoch {epoch:03d} {mark} | "
                        f"Train Loss: "
                        f"{e_loss / len(train_loader):.4f} | "
                        f"Val Rp: {r:.4f} | "
                        f"Val RMSE: {rmse:.4f} | "
                        f"LR: {current_lr:.2e}"
                    )

                if r > best_rp:
                    best_rp = r
                    torch.save(
                        model.state_dict(),
                        best_model_path
                    )

            print(
                f"{ratio}% - Fold {fold + 1} completed. "
                f"Best internal validation Rp: {best_rp:.4f}"
            )

    print(
        "\nAll 30 models have been trained successfully "
        "(6 similarity ratios x 5 folds)."
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    train_5fold_similarity_models()