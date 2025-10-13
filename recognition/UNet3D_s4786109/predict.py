import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from dataset import MRIDataset
from modules import UNet3D_Improved

# ---------------- paths & params ----------------
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "model", "model.pth")
IMAGE_DIR = os.path.join(os.path.dirname(__file__), 'data', 'semantic_MRs')
MASK_DIR  = os.path.join(os.path.dirname(__file__), 'data', 'semantic_labels_only')
VISUALS_DIR  = os.path.join(os.path.dirname(__file__), "predict_imgs")
NUM_CLASSES  = 6
BATCH_SIZE   = 1   # visualize one volume at a time (keeps code simple)
TARGET_SIZE  = (256, 256, 128)
TARGET_SP    = (1.0, 1.0, 1.0)

os.makedirs(VISUALS_DIR, exist_ok=True)

# ---------------- device & amp ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_bf16 = (device.type == 'cuda') and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

# ---------------- dataset/loader (reuse training preprocessing!) ----------------
eval_ds = MRIDataset(
    image_dir=IMAGE_DIR, mask_dir=MASK_DIR,
    augment=False, normalize="minmax", cache=False,
    target_size=TARGET_SIZE, target_spacing=TARGET_SP
)
eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------------- model ----------------
model = UNet3D_Improved(in_channels=1, out_channels=NUM_CLASSES, base=32)
state = torch.load(MODEL_PATH, map_location='cpu')
model.load_state_dict(state)
model.to(device).eval()

# ---------------- discrete colormap for classes ----------------
# class 0 = transparent background; pick 5 distinct colors for classes 1..5
palette = np.array([
    [0,0,0,0],       # bg transparent
    [230,25,75,180], # red
    [60,180,75,180], # green
    [0,130,200,180], # blue
    [245,130,48,180],# orange
    [145,30,180,180] # purple
], dtype=np.uint8) / 255.0
cmap = ListedColormap(palette)
norm = BoundaryNorm(np.arange(NUM_CLASSES+1)-0.5, NUM_CLASSES)

def overlay_axes(ax, img2d, lbl2d):
    ax.imshow(img2d, cmap='gray', origin='lower', interpolation='nearest')
    # mask background to transparent
    lbl_ma = np.ma.masked_where(lbl2d == 0, lbl2d)
    ax.imshow(lbl_ma, cmap=cmap, norm=norm, origin='lower', interpolation='nearest', alpha=1.0)
    ax.axis('off')

def save_triplanar(figpath, vol, lbl, title_prefix=""):
    # vol: (D,H,W) in [0,1], lbl: (D,H,W) ints
    D,H,W = vol.shape
    d,h,w = D//2, H//2, W//2
    fig, axes = plt.subplots(1, 3, figsize=(13,4))
    overlay_axes(axes[0], vol[d], lbl[d]); axes[0].set_title(f"{title_prefix}Axial z={d}")
    overlay_axes(axes[1], vol[:,h,:], lbl[:,h,:]); axes[1].set_title(f"{title_prefix}Coronal y={h}")
    overlay_axes(axes[2], vol[:,:,w], lbl[:,:,w]); axes[2].set_title(f"{title_prefix}Sagittal x={w}")
    plt.tight_layout()
    plt.savefig(figpath, dpi=150); plt.close()

def save_axial_montage(figpath, vol, lbl, num=16):
    D,H,W = vol.shape
    idxs = np.linspace(0, D-1, num, dtype=int)
    rows, cols = int(np.ceil(num/4)), min(4, num)
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
    axes = np.array(axes).reshape(rows, cols)
    for k, z in enumerate(idxs):
        r,c = divmod(k, cols)
        overlay_axes(axes[r,c], vol[z], lbl[z]); axes[r,c].set_title(f"z={z}")
    for k in range(len(idxs), rows*cols):
        r,c = divmod(k, cols); axes[r,c].axis('off')
    plt.tight_layout(); plt.savefig(figpath, dpi=150); plt.close()

# ---------------- inference & save visuals ----------------
with torch.no_grad():
    for idx, (images, masks) in enumerate(eval_loader):
        # images: (B,1,D,H,W) in [0,1], masks: (B,D,H,W) ints
        images = images.to(device, non_blocking=True)
        with autocast(enabled=(device.type=='cuda'), dtype=amp_dtype):
            logits = model(images)                 # (B,C,D,H,W)
            pred = logits.argmax(dim=1).cpu()      # (B,D,H,W)

        img_np = images[0,0].cpu().numpy()         # (D,H,W) float
        gt_np  = masks[0].cpu().numpy().astype(np.int32)
        pr_np  = pred[0].numpy().astype(np.int32)

        case_dir = os.path.join(VISUALS_DIR, f"case_{idx:03d}")
        os.makedirs(case_dir, exist_ok=True)

        # triplanar
        save_triplanar(os.path.join(case_dir, "triplanar_gt.png"),  img_np, gt_np, "GT ")
        save_triplanar(os.path.join(case_dir, "triplanar_pred.png"),img_np, pr_np, "Pred ")

        # axial montage
        save_axial_montage(os.path.join(case_dir, "montage_gt.png"),  img_np, gt_np, 16)
        save_axial_montage(os.path.join(case_dir, "montage_pred.png"),img_np, pr_np, 16)

print(f"Visuals saved in: {VISUALS_DIR}")