import os
import torch
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import seaborn as sns
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
from tqdm import tqdm

from model import GeometryAwareGNN

plt.rcParams.update({'font.size': 12, 'figure.dpi': 300, 'font.family': 'sans-serif'})


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, id_list):
        self.data_dir = data_dir
        self.valid_ids = [pid.strip().lower() for pid in id_list if os.path.exists(os.path.join(data_dir, f"{pid.strip().lower()}.pt"))]
        if not hasattr(self, 'printed'):
            print(f"Number of available samples: {len(self.valid_ids)}")
            self.printed = True

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        pid = self.valid_ids[idx]
        pt_path = os.path.join(self.data_dir, f"{pid}.pt")
        return torch.load(pt_path, weights_only=False)


def masked_loss(pred, target, criterion):
    mask = target > 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return criterion(pred[mask], target[mask])


def plot_final_results(history, all_train_losses, final_true, final_pred):
    def get_stats(data_list):
        if not data_list: return None, None, None
        min_l = min([len(x) for x in data_list])
        data_np = np.array([x[:min_l] for x in data_list])
        mean_val = np.mean(data_np, axis=0)
        std_val = np.std(data_np, axis=0)
        return range(1, min_l + 1), mean_val, std_val

    epochs_l, avg_loss, _ = get_stats(all_train_losses)
    _, avg_rp, _ = get_stats(history['rp'])

    if avg_loss is not None:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs_l, avg_loss, color='tab:red', lw=2, label='Train Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss', color='tab:red')
        ax2 = ax1.twinx()
        ax2.plot(epochs_l, avg_rp, color='tab:blue', lw=2, label='Val $R_p$')
        ax2.set_ylabel('Pearson $R_p$', color='tab:blue')
        plt.title('Fig 1: Generalization Learning Dynamics (5-Fold Average)')
        plt.grid(axis='y', ls='--', alpha=0.3)
        plt.savefig('fig1_gen_kinetics.png')
        plt.close()

    plt.figure(figsize=(18, 5))
    metrics_keys = ['rp', 'rmse', 'mae']
    titles = ['Pearson $R_p$', 'RMSE', 'MAE']
    colors = ['#1f77b4', '#d62728', '#2ca02c']

    for i, key in enumerate(metrics_keys):
        plt.subplot(1, 3, i+1)
        epochs, mean_val, std_val = get_stats(history[key])
        if mean_val is not None:
            for fold_data in history[key]:
                plt.plot(range(1, len(fold_data)+1), fold_data, alpha=0.1, color=colors[i])
            plt.plot(epochs, mean_val, color=colors[i], lw=2.5, label='Mean')
            plt.fill_between(
                epochs,
                mean_val - std_val,
                mean_val + std_val,
                color=colors[i],
                alpha=0.2,
                label='Plus or Minus 1 Std'
            )
            plt.title(titles[i], fontweight='bold')
            plt.xlabel('Epochs')
            plt.legend(loc='best', fontsize=9)
            plt.grid(ls='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig2_gen_cv_metrics.png')
    plt.close()

    if len(final_true) > 1:
        plt.figure(figsize=(8, 8))
        sns.scatterplot(x=final_true, y=final_pred, alpha=0.4, color='#4CAF50', edgecolor='w')
        plt.plot(
            [final_true.min(), final_true.max()],
            [final_true.min(), final_true.max()],
            'r--',
            lw=2
        )
        rp_val = pearsonr(final_true, final_pred)[0]
        plt.title(f'Temporal Generalization (Peak Performance)\nOverall $R_p$: {rp_val:.3f}')
        plt.xlabel('Experimental (pK)')
        plt.ylabel('Predicted (pK)')
        plt.grid(alpha=0.2)
        plt.savefig('fig3_gen_correlation.png')
        plt.close()


def train_cv():
    DATA_DIR = "processed_data/graphs"
    SPLITS_DIR = "processed_data/splits"

    TRAIN_LIST_FILE = "train_generalization_2020.txt"

    WEIGHTS_DIR = "weights_gen"
    CHECKPOINT_FILE = os.path.join(WEIGHTS_DIR, "latest_checkpoint.pth")
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    MAX_EPOCHS = 100
    BATCH_SIZE = 16
    LR = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    split_path = os.path.join(SPLITS_DIR, TRAIN_LIST_FILE)
    if not os.path.exists(split_path):
        raise FileNotFoundError(
            f"Generalization training list not found: {split_path}. "
            f"Please confirm that the dataset splitting script has been run."
        )

    with open(split_path, 'r') as f:
        all_train_ids = np.array([line.strip().lower() for line in f if line.strip()])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    start_fold = 0
    start_epoch = 1
    history = {'rp': [], 'rmse': [], 'mae': []}
    all_train_losses = []
    final_true_all, final_pred_all = [], []
    f_rp, f_rmse, f_mae, f_loss = [], [], [], []
    best_fold_rp = -1.0
    best_fold_preds, best_fold_labels = [], []
    checkpoint = None

    if os.path.exists(CHECKPOINT_FILE):
        print("\nGeneralization training checkpoint found. Restoring the previous training state...")
        checkpoint = torch.load(CHECKPOINT_FILE, weights_only=False)

        start_fold = checkpoint['fold']
        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint['history']
        all_train_losses = checkpoint['all_train_losses']
        final_true_all = checkpoint['final_true_all']
        final_pred_all = checkpoint['final_pred_all']

        if start_epoch > MAX_EPOCHS:
            start_fold += 1
            start_epoch = 1
        else:
            best_fold_rp = checkpoint['best_fold_rp']
            best_fold_preds = checkpoint['best_fold_preds']
            best_fold_labels = checkpoint['best_fold_labels']
            current_metrics = checkpoint['current_fold_metrics']
            f_rp = current_metrics['f_rp']
            f_rmse = current_metrics['f_rmse']
            f_mae = current_metrics['f_mae']
            f_loss = current_metrics['f_loss']

        print(
            f"Checkpoint restored successfully. Generalization training will resume "
            f"from fold {start_fold+1}, epoch {start_epoch}."
        )

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_train_ids)):
        if fold < start_fold:
            continue

        print(f"\nRunning fold {fold+1}/5 for the full {MAX_EPOCHS} epochs...")

        train_loader = DataLoader(
            PDBbindDataset(DATA_DIR, all_train_ids[train_idx]),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )
        val_loader = DataLoader(
            PDBbindDataset(DATA_DIR, all_train_ids[val_idx]),
            batch_size=BATCH_SIZE,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        model = GeometryAwareGNN().to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=10
        )
        criterion = torch.nn.SmoothL1Loss()

        if fold == start_fold and start_epoch > 1 and checkpoint is not None:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        elif fold > start_fold:
            f_rp, f_rmse, f_mae, f_loss = [], [], [], []
            best_fold_rp = -1.0
            best_fold_preds, best_fold_labels = [], []

        for epoch in range(1, MAX_EPOCHS + 1):
            if fold == start_fold and epoch < start_epoch:
                continue

            model.train()
            e_loss = 0
            pbar = tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch}")

            for batch in pbar:
                batch = batch.to(DEVICE)
                optimizer.zero_grad()

                p_aff, p_aux = model(batch)

                loss = masked_loss(p_aff.view(-1), batch.y[:, 0], criterion)

                if p_aux is not None:
                    loss = loss + 0.5 * masked_loss(
                        p_aux.view(-1),
                        batch.y[:, 1],
                        criterion
                    )

                loss.backward()
                optimizer.step()
                e_loss += loss.item()
                pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

            f_loss.append(e_loss / len(train_loader))

            model.eval()
            preds_list, labels_list = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(DEVICE)
                    p_aff, _ = model(batch)
                    mask = batch.y[:, 0] > 0

                    preds_list.extend(p_aff.view(-1)[mask].cpu().numpy())
                    labels_list.extend(batch.y[:, 0][mask].cpu().numpy())

            preds_list, labels_list = np.array(preds_list), np.array(labels_list)

            r = pearsonr(preds_list, labels_list)[0]
            rmse = np.sqrt(mean_squared_error(labels_list, preds_list))
            mae = mean_absolute_error(labels_list, preds_list)

            f_rp.append(r)
            f_rmse.append(rmse)
            f_mae.append(mae)

            scheduler.step(r)
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"   Val -> Rp: {r:.4f} | RMSE: {rmse:.4f} | "
                f"MAE: {mae:.4f} | LR: {current_lr:.2e}"
            )

            if r > best_fold_rp:
                best_fold_rp = r
                torch.save(
                    model.state_dict(),
                    os.path.join(WEIGHTS_DIR, f"best_model_fold_{fold+1}.pth")
                )
                best_fold_preds = preds_list
                best_fold_labels = labels_list

            torch.save({
                'fold': fold,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_fold_rp': best_fold_rp,
                'best_fold_preds': best_fold_preds,
                'best_fold_labels': best_fold_labels,
                'history': history,
                'all_train_losses': all_train_losses,
                'final_true_all': final_true_all,
                'final_pred_all': final_pred_all,
                'current_fold_metrics': {
                    'f_rp': f_rp,
                    'f_rmse': f_rmse,
                    'f_mae': f_mae,
                    'f_loss': f_loss
                }
            }, CHECKPOINT_FILE)

        final_true_all.extend(best_fold_labels)
        final_pred_all.extend(best_fold_preds)

        history['rp'].append(f_rp)
        history['rmse'].append(f_rmse)
        history['mae'].append(f_mae)
        all_train_losses.append(f_loss)

        plot_final_results(
            history,
            all_train_losses,
            np.array(final_true_all),
            np.array(final_pred_all)
        )

    print(
        f"\nFive-fold cross-validation for the generalization model has been completed. "
        f"You can safely delete {CHECKPOINT_FILE}."
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')
    train_cv()