import torch
import torch.optim as optim
import numpy as np
from pathlib import Path

from modules import UNet3D
from dataset import Dataset
from utils import DiceLoss

# CONFIG & HYPERPARAMS ########################################################

print("\nsetting up training environment...")

# device config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"using device: {device}")
if torch.cuda.is_available():
    print(f"gpu: {torch.cuda.get_device_name()}")
    print(
        f"gpu memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# data config
DATA_PATH = "data"
INPUT_SIZE = (256, 256, 128)  # height x width x depth
NUM_CLASSES = 6  # background, bladder, body, bone, rectum, prostate
TEST_RATIO = 0.2
RANDOM_SEED = 420

# model config
IN_CHANNELS = 1  # single channel MR images
INIT_FEATURES = 64  # you can reduce this to 32 if you run into GPU memory issues

# training hyperparameters
BATCH_SIZE = 2  # small bc 3D volume memory requirements
LEARNING_RATE = 1e-4  # consistent with UNet paper
NUM_EPOCHS = 100
WEIGHT_DECAY = 1e-5

# early stopping
PATIENCE = 15
MIN_DELTA = 1e-4

# checkpointing
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
BEST_MODEL_PATH = CHECKPOINT_DIR / "unet3d_best.pth"

# set random seeds
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

# DATA LOADING ################################################################

print("\nloading data...")

dataset = Dataset(DATA_PATH)
train_cases, test_cases = dataset.create_train_test_split(
    test_ratio=TEST_RATIO,
    random_seed=RANDOM_SEED
)

print(f"train cases: {len(train_cases)}")
print(f"test cases: {len(test_cases)}")

# load training data
train_mr, train_labels = dataset.load_images_3D(
    case_ids=train_cases,
    normImage=True,
    orient=True
)

# load test data
test_mr, test_labels = dataset.load_images_3D(
    case_ids=test_cases,
    normImage=True,
    orient=True
)

print(f"train data shape: {train_mr.shape}")
print(f"test data shape: {test_mr.shape}")

# MODEL INITIALISATION ########################################################

print("\ninitialising model...")

model = UNet3D(
    in_channels=IN_CHANNELS,
    num_classes=NUM_CLASSES,
    init_features=INIT_FEATURES
).to(device)

# count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel()
                       for p in model.parameters() if p.requires_grad)
print(f"total parameters: {total_params:,}")
print(f"trainable parameters: {trainable_params:,}")

# LOSS & OPTIMISER ############################################################

criterion = DiceLoss(num_classes=NUM_CLASSES)
optimiser = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimiser,
    mode='max',  # maximise dice score
    factor=0.5,
    patience=5,
    verbose=True
)

# print specs
print(f"loss function: DiceLoss")
print(f"optimiser: Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
print(f"scheduler: ReduceLROnPlateau")

# TRAINING ####################################################################

print("\ntraining...")

# training metrics storage
train_losses = []
val_dice_scores = []
best_dice = 0.0
patience_counter = 0

for epoch in range(NUM_EPOCHS):
    print(f"\nepoch [{epoch+1}/{NUM_EPOCHS}]")

    model.train()
    epoch_loss = 0.0

    model.eval()
    with torch.no_grad():
        pass

    # TODO: implement training logic


# EVALUATION ##################################################################

print("\evaluating...")

# load best model
model.load_state_dict(torch.load(BEST_MODEL_PATH))
model.eval()

# TODO: evaluate

# PLOTTING ####################################################################

print("\nplotting results...")

# TODO: plot