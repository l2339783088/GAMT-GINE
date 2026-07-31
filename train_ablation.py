import os
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from scipy.stats import pearsonr
from tqdm import tqdm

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


def masked_loss(pred, target, criterion):
    mask = target > 0

    if mask.sum() == 0:
        return torch.tensor(
            0.0,
            device=pred.device,
            requires_grad=True
        )

    return criterion(pred[mask], target[mask])


def create_model(ablation_mode, device):
    if ablation_mode == "NoRBF":
        return GNN_NoRBF().to(device)

    if ablation_mode == "WithBN":
        return GNN_WithBN().to(device)

    if ablation_mode == "NoMultiTask":
        return GeometryAwareGNN().to(device)

    raise ValueError(f"Unknown ablation mode: {ablation_mode}")


def train_single_ablation(ablation_mode):
    DATA_DIR = "processed_data/graphs"
    TRAIN_LIST_FILE = "processed_data/splits/train_baseline_2016.txt"

    OUT_DIR = os.path.join(
        "ablation_results",
        ablation_mode
    )
    os.makedirs(OUT_DIR, exist_ok=True)

    CHECKPOINT_FILE = os.path.join(
        OUT_DIR,
        f"latest_checkpoint_{ablation_mode}.pth"
    )

    MAX_EPOCHS = 100
    BATCH_SIZE = 12
    LR = 1e-4
    DEVICE = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    if not os.path.exists(TRAIN_LIST_FILE):
        raise FileNotFoundError(
            f"Training list not found: {TRAIN_LIST_FILE}"
        )

    with open(TRAIN_LIST_FILE, 'r') as f:
        all_train_ids = np.array([
            line.strip().lower()
            for line in f
            if line.strip()
        ])

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    start_fold = 0
    start_epoch = 1
    best_fold_rp = -1.0
    history = {'rp': []}
    checkpoint = None

    if os.path.exists(CHECKPOINT_FILE):
        print(
            f"\nCheckpoint found for {ablation_mode}. "
            f"Restoring training state..."
        )

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            weights_only=False
        )

        start_fold = checkpoint['fold']
        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint['history']
        best_fold_rp = checkpoint['best_fold_rp']

        if start_epoch > MAX_EPOCHS:
            start_fold += 1
            start_epoch = 1

    if start_fold >= 5:
        print(
            f"\nAblation experiment [{ablation_mode}] "
            f"has already been completed."
        )
        return

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(all_train_ids)
    ):
        if fold < start_fold:
            continue

        print(
            f"\nRunning ablation experiment "
            f"[{ablation_mode}] - Fold {fold + 1}/5..."
        )

        train_loader = DataLoader(
            PDBbindDataset(
                DATA_DIR,
                all_train_ids[train_idx]
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            PDBbindDataset(
                DATA_DIR,
                all_train_ids[val_idx]
            ),
            batch_size=BATCH_SIZE,
            num_workers=0
        )

        model = create_model(
            ablation_mode,
            DEVICE
        )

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

        if (
            fold == start_fold
            and start_epoch > 1
            and checkpoint is not None
        ):
            model.load_state_dict(
                checkpoint['model_state_dict']
            )
            optimizer.load_state_dict(
                checkpoint['optimizer_state_dict']
            )
            scheduler.load_state_dict(
                checkpoint['scheduler_state_dict']
            )

        elif fold > start_fold:
            best_fold_rp = -1.0

        for epoch in range(1, MAX_EPOCHS + 1):
            if (
                fold == start_fold
                and epoch < start_epoch
            ):
                continue

            model.train()

            pbar = tqdm(
                train_loader,
                desc=(
                    f"{ablation_mode} "
                    f"Fold {fold + 1} "
                    f"Epoch {epoch}"
                )
            )

            for batch in pbar:
                batch = batch.to(DEVICE)
                optimizer.zero_grad()

                p_aff, p_aux = model(batch)

                loss = masked_loss(
                    p_aff.view(-1),
                    batch.y[:, 0],
                    criterion
                )

                if (
                    ablation_mode != "NoMultiTask"
                    and p_aux is not None
                ):
                    loss = loss + 0.5 * masked_loss(
                        p_aux.view(-1),
                        batch.y[:, 1],
                        criterion
                    )

                loss.backward()
                optimizer.step()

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
                        p_aff.view(-1)[mask]
                        .cpu()
                        .numpy()
                    )

                    labels_list.extend(
                        batch.y[:, 0][mask]
                        .cpu()
                        .numpy()
                    )

            r = pearsonr(
                preds_list,
                labels_list
            )[0]

            scheduler.step(r)

            print(
                f"Validation -> Rp: {r:.4f}"
            )

            if r > best_fold_rp:
                best_fold_rp = r

                torch.save(
                    model.state_dict(),
                    os.path.join(
                        OUT_DIR,
                        f"best_model_fold_{fold + 1}.pth"
                    )
                )

            torch.save({
                'fold': fold,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_fold_rp': best_fold_rp,
                'history': history
            }, CHECKPOINT_FILE)

    print(
        f"\nAblation experiment [{ablation_mode}] completed."
    )


def train_all_ablations():
    print(
        f"Starting {len(ABLATION_MODES)} ablation experiments."
    )

    for experiment_index, ablation_mode in enumerate(
        ABLATION_MODES,
        start=1
    ):
        print("\n" + "=" * 60)
        print(
            f"Ablation experiment "
            f"{experiment_index}/{len(ABLATION_MODES)}: "
            f"{ablation_mode}"
        )
        print("=" * 60)

        train_single_ablation(ablation_mode)

    print("\nAll ablation experiments have been completed.")


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    train_all_ablations()
