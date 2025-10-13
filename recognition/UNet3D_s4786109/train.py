import os, numpy as np, torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import MRIDataset
from modules import UNet3D_Improved

# ------------------- config -------------------
IMAGE_DIR = os.path.join(os.path.dirname(__file__), 'data', 'semantic_MRs')
MASK_DIR  = os.path.join(os.path.dirname(__file__), 'data', 'semantic_labels_only')
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "model", "model.pth")

NUM_CLASSES = 6
BATCH_SIZE = 2
EPOCHS = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
SPLIT_RATIO = [0.8, 0.1, 0.1]  # train, val, test
PATIENCE = 5                # early stopping patience on val Dice
GRAD_CLIP = 1.0
# EARLY_STOPPING_THRESHOLD = 0.7  # optional: stop if all classes exceed this Dice

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')  # harmless on non-Ampere

# AMP dtype choice
use_bf16 = (device.type == 'cuda') and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

from torch.amp import GradScaler, autocast
scaler = GradScaler(enabled=(device.type == 'cuda' and amp_dtype == torch.float16))

# ------------------- datasets & splits -------------------
# Build one dataset for train (augment=True) and one for eval (augment=False)
common_kwargs = dict(
    image_dir=IMAGE_DIR, mask_dir=MASK_DIR,
    normalize="minmax", cache=False,
    target_size=(256, 256, 128),
    target_spacing=(1.0, 1.0, 1.0),
)
dataset_eval  = MRIDataset(augment=False, **common_kwargs)
dataset_train = MRIDataset(augment=True,  **common_kwargs)

N = len(dataset_eval)
train_size = int(SPLIT_RATIO[0] * N)
val_size   = int(SPLIT_RATIO[1] * N)
test_size  = N - train_size - val_size

g = torch.Generator().manual_seed(42)
all_indices = torch.randperm(N, generator=g).tolist()
train_idx = all_indices[:train_size]
val_idx   = all_indices[train_size: train_size+val_size]
test_idx  = all_indices[train_size+val_size:]

train_dataset = Subset(dataset_train, train_idx)  # augment=True
val_dataset   = Subset(dataset_eval,  val_idx)    # augment=False
test_dataset  = Subset(dataset_eval,  test_idx)   # augment=False

pin = (device.type == 'cuda')
loader_kwargs = dict(batch_size=BATCH_SIZE, pin_memory=pin, num_workers=4, persistent_workers=True)
train_loader = DataLoader(train_dataset, shuffle=True,  **loader_kwargs)
val_loader   = DataLoader(val_dataset,   shuffle=False, **loader_kwargs)
test_loader  = DataLoader(test_dataset,  shuffle=False, **loader_kwargs)

# ------------------- model/optim -------------------
model = UNet3D_Improved(in_channels=1, out_channels=NUM_CLASSES, base=32).to(device)
criterion = nn.CrossEntropyLoss()  # consider class weights if severe imbalance
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

# ------------------- metrics -------------------

# For a proper "global" Dice: accumulate intersections/denominators over the whole loader
@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    total_loss = 0.0
    # accumulators for global dice
    start_c = 1  # ignore background in mean
    inter = torch.zeros(NUM_CLASSES-start_c, device=device, dtype=torch.float64)
    denom = torch.zeros(NUM_CLASSES-start_c, device=device, dtype=torch.float64)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)          # (B,1,D,H,W)
        masks  = masks.to(device, non_blocking=True)           # (B,D,H,W)
        with autocast(enabled=(device.type=='cuda'), dtype=amp_dtype):
            logits = model(images)                             # (B,C,D,H,W)
            loss = criterion(logits, masks)
        total_loss += float(loss)

        pred = logits.argmax(dim=1)
        for i, c in enumerate(range(start_c, NUM_CLASSES)):
            pc = (pred == c)
            tc = (masks == c)
            inter[i] += (pc & tc).sum()
            denom[i] += pc.sum() + tc.sum()

    dice_per_class = ((2*inter + 1e-6) / (denom + 1e-6)).detach().cpu().numpy()
    mean_dice = float(np.mean(dice_per_class)) if len(dice_per_class) else 0.0
    return total_loss/len(loader), dice_per_class, mean_dice

# ------------------- train loop -------------------
best_val = -1.0
epochs_no_improve = 0

for epoch in range(1, EPOCHS+1):
    model.train()
    running = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)  # (B,D,H,W)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=(device.type=='cuda'), dtype=amp_dtype):
            logits = model(images)                    # (B,C,D,H,W)
            loss = criterion(logits, masks)           # NO squeeze here

        scaler.scale(loss).backward()
        # AMP-safe grad clipping
        scaler.unscale_(optimizer)
        if GRAD_CLIP is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        scaler.step(optimizer)
        scaler.update()

        running += float(loss)
        pbar.set_postfix(loss=f"{running/len(pbar):.4f}")

    sched.step()
    train_loss = running/len(train_loader)

    # ---- validation
    val_loss, val_dice_per_cls, val_dice = eval_epoch(model, val_loader)
    print(f"\nTrain loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | "
          f"Val Dice (mean,no-bg): {val_dice:.4f}")
    print("Val Dice per class (no-bg):", np.round(val_dice_per_cls, 4))

    # Optional code for early stopping if criteria is met
    # if np.all(val_dice_per_cls >= EARLY_STOPPING_THRESHOLD):
    #     print(f'Early stopping at epoch {epoch}, all classes have Dice scores ≥ {EARLY_STOPPING_THRESHOLD:.1f}')
    #     torch.save(model.state_dict(), MODEL_SAVE_PATH)
    #     break

    # ---- early stopping on mean (no-bg) dice
    improved = val_dice > best_val + 1e-4
    if improved:
        best_val = val_dice
        epochs_no_improve = 0
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✓ Saved new best model (Dice={best_val:.4f}) → {MODEL_SAVE_PATH}")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping (no improvement for {PATIENCE} epochs).")
            break

# ------------------- test -------------------
test_loss, test_dice_per_cls, test_dice = eval_epoch(model, test_loader)
print(f"\nTest loss: {test_loss:.4f}")
print("Test Dice per class (no-bg):", np.round(test_dice_per_cls, 4))
print(f"Test Dice (mean,no-bg): {test_dice:.4f}")