import matplotlib.pyplot as plt
import torch
import torch.optim as optim
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import sys

from modules import UNet3D, DeepSupervisionDiceLoss
from dataset import Dataset
from utils import calc_dice_score, augment_3d_volume

# CONFIG & HYPERPARAMS ########################################################


def train():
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
    # you can change INIT_FEATURES to 16, 32, 64, 128 depending on your GPU memory
    INIT_FEATURES = 16  # default value

    # training hyperparameters
    BATCH_SIZE = 1  # small bc 3D volume memory requirements
    LEARNING_RATE = 1e-4  # consistent with UNet paper
    NUM_EPOCHS = 100  # max epochs - early stopping will likely stop earlier
    WEIGHT_DECAY = 1e-5

    # early stopping
    # stop if no improvement for 10 epochs (prevents overfitting on small dataset)
    PATIENCE = 10
    MIN_DELTA = 1e-4

    # data augmentation
    USE_AUGMENTATION = True  # enable augmentation during training

    # checkpointing
    CHECKPOINT_DIR = Path("checkpoints")
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    BEST_MODEL_PATH = CHECKPOINT_DIR / "unet3d_best.pth"

    # print training configuration
    print("\nTRAINING CONFIGURATION:")
    print("data config:")
    print(f"  input size: {INPUT_SIZE}")
    print(f"  number of classes: {NUM_CLASSES}")
    print(f"  test ratio: {TEST_RATIO}")
    print(f"model config:")
    print(f"  initial features: {INIT_FEATURES}")
    print(f"training hyperparameters:")
    print(f"  batch size: {BATCH_SIZE}")
    print(f"  learning rate: {LEARNING_RATE}")
    print(f"  weight decay: {WEIGHT_DECAY}")
    print(f"  number of epochs: {NUM_EPOCHS}")
    print(f"early stopping:")
    print(f"  patience: {PATIENCE}")
    print(f"  minimum delta: {MIN_DELTA}")
    print(f"data augmentation:")
    print(f"  enabled: {USE_AUGMENTATION}")
    print(f"checkpointing:")
    print(f"  checkpoint directory: {CHECKPOINT_DIR}")
    print(f"  best model path: {BEST_MODEL_PATH}")
    print(f"other:")
    print(f"  random seed: {RANDOM_SEED}")

    # set random seeds
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(RANDOM_SEED)
        # enable memory optimisation
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        # clear any existing CUDA cache
        torch.cuda.empty_cache()
        gc.collect()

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

    criterion = DeepSupervisionDiceLoss(num_classes=NUM_CLASSES, weights=[
                                        1.0, 0.25, 0.25, 0.25, 0.25])
    optimiser = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode='max',  # maximise dice score
        factor=0.5,
        patience=5
    )

    # print specs
    print(f"loss function: DeepSupervisionDiceLoss")
    print(f"optimiser: Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    print(f"scheduler: ReduceLROnPlateau")

    # DATA PREPPROCESSING ##########################################################

    print("\npreprocessing data...")

    # convert numpty dumpty arrays to tensors
    train_mr_tensor = torch.FloatTensor(
        train_mr).unsqueeze(1)  # add channel dim
    train_labels_tensor = torch.LongTensor(train_labels)
    test_mr_tensor = torch.FloatTensor(test_mr).unsqueeze(1)
    test_labels_tensor = torch.LongTensor(test_labels)

    # datasets
    train_dataset = torch.utils.data.TensorDataset(
        train_mr_tensor, train_labels_tensor)
    test_dataset = torch.utils.data.TensorDataset(
        test_mr_tensor, test_labels_tensor)

    # data loaders
    # pin_memory speeds up GPU transfer when using CUDA
    # num_workers enables parallel data loading (set based on CPU cores)
    # persistent_workers avoids worker reinitialisation overhead
    # Windows has issues with multiprocessing, so use 0 workers on Windows
    NUM_WORKERS = 0 if sys.platform == 'win32' else 6
    PIN_MEMORY = torch.cuda.is_available()  # only pin memory if using GPU

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        # only use persistent workers if using multiprocessing
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=2 if NUM_WORKERS > 0 else None  # prefetch batches
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=2 if NUM_WORKERS > 0 else None
    )

    print(f"train batches: {len(train_loader)}")
    print(f"test batches: {len(test_loader)}")
    print(
        f"data loader optimisation: num_workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}, persistent_workers={NUM_WORKERS > 0}")

    # TRAINING ####################################################################

    print("\ntraining...")

    # training metrics storage
    train_losses = []
    val_dice_scores = []
    best_dice = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\nepoch [{epoch+1}/{NUM_EPOCHS}]")

        # TRAINING PHASE
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        train_bar = tqdm(
            train_loader, 
            desc=f"Train Epoch {epoch+1}/{NUM_EPOCHS}", 
            leave=True,
            file=sys.stderr,  # write to stderr for nice terminal display
            dynamic_ncols=True,  # adapt to terminal width
            mininterval=0.1  # update at least every 0.1s
        )
        for _, (data, target) in enumerate(train_bar):
            # apply data augmentation during training
            if USE_AUGMENTATION and model.training:
                # convert to numpy for augmentation
                # remove channel dim for augmentation
                data_np = data.squeeze(1).cpu().numpy()
                target_np = target.cpu().numpy()

                # apply augmentation to each sample in batch
                data_aug = []
                target_aug = []
                for i in range(data_np.shape[0]):
                    vol_aug, label_aug = augment_3d_volume(
                        data_np[i], target_np[i],
                        rotation_range=15.0,
                        scale_range=(0.9, 1.1),
                        gamma_range=(0.8, 1.2),
                        flip_prob=0.5,
                        apply_prob=0.5
                    )
                    data_aug.append(vol_aug)
                    target_aug.append(label_aug)

                # convert back to tensors
                data = torch.FloatTensor(np.array(data_aug)).unsqueeze(1)
                target = torch.LongTensor(np.array(target_aug))

            # non_blocking=True allows overlap of data transfer with computation when using pin_memory
            data, target = data.to(device, non_blocking=True), target.to(
                device, non_blocking=True)

            # zero gradients
            optimiser.zero_grad()

            # forward pass
            output = model(data)
            loss = criterion(output, target)

            # backward pass
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            num_batches += 1

            # update progress bar with current loss
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})

            # memory cleanup after each batch
            del output, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)
        
        # update progress bar with final average loss before moving to validation
        train_bar.set_postfix({'loss': f'{avg_train_loss:.4f} (avg)'})
        train_bar.close()
        
        # Write completion summary to stdout (for log file) - tqdm is on stderr
        elapsed_time = train_bar.format_dict.get('elapsed_time', 0)
        rate = train_bar.format_dict.get('rate', 0)
        if elapsed_time > 0:
            print(f"Train Epoch {epoch+1}/{NUM_EPOCHS}: {num_batches}/{num_batches} batches, "
                  f"avg_loss={avg_train_loss:.4f}, time={elapsed_time:.1f}s, rate={rate:.2f}it/s")

        # VALIDATION PHASE
        model.eval()
        val_dice = 0.0
        val_batches = 0

        with torch.no_grad():
            validation_bar = tqdm(
                test_loader, 
                desc=f"Valid Epoch {epoch+1}/{NUM_EPOCHS}", 
                leave=True,
                file=sys.stderr,  # write to stderr for nice terminal display
                dynamic_ncols=True,  # adapt to terminal width
                mininterval=0.1  # update at least every 0.1s
            )
            for data, target in validation_bar:
                # non_blocking=True allows overlap of data transfer with computation when using pin_memory
                data, target = data.to(device, non_blocking=True), target.to(
                    device, non_blocking=True)

                # forward pass
                output = model(data)

                # calculate dice score for this batch
                probs = torch.softmax(output, dim=1)
                pred_labels = torch.argmax(probs, dim=1)

                # simple dice calculation (can be improved)
                batch_dice = calc_dice_score(
                    pred_labels, target, NUM_CLASSES)
                val_dice += batch_dice.item()
                val_batches += 1

                # update progress bar with current dice score
                validation_bar.set_postfix({'dice': f'{batch_dice:.4f}'})

                # memory cleanup after each batch
                del output, probs, pred_labels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        avg_val_dice = val_dice / val_batches
        val_dice_scores.append(avg_val_dice)
        
        # update progress bar with final average dice before moving to next epoch
        validation_bar.set_postfix({'dice': f'{avg_val_dice:.4f} (avg)'})
        validation_bar.close()
        
        # Write completion summary to stdout (for log file) - tqdm is on stderr
        elapsed_time = validation_bar.format_dict.get('elapsed_time', 0)
        rate = validation_bar.format_dict.get('rate', 0)
        if elapsed_time > 0:
            print(f"Valid Epoch {epoch+1}/{NUM_EPOCHS}: {val_batches}/{val_batches} batches, "
                  f"avg_dice={avg_val_dice:.4f}, time={elapsed_time:.1f}s, rate={rate:.2f}it/s")

        print(
            f"  train loss: {avg_train_loss:.4f}, val dice: {avg_val_dice:.4f}")

        # learning rate scheduling
        scheduler.step(avg_val_dice)

        # model checkpointing
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  new best model saved! dice: {best_dice:.4f}")
        else:
            patience_counter += 1
            print(f"  no improvement ({patience_counter}/{PATIENCE})")

        # early stopping
        if patience_counter >= PATIENCE:
            print(f"\nearly stopping at epoch {epoch+1}")
            break

    # EVALUATION ##################################################################

    print("\nevaluating...")

    # load best model
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    # final evaluation on test set
    test_dice_scores = []
    class_dice_scores = [[] for _ in range(NUM_CLASSES)]

    with torch.no_grad():
        for data, target in test_loader:
            # non_blocking=True allows overlap of data transfer with computation when using pin_memory
            data, target = data.to(device, non_blocking=True), target.to(
                device, non_blocking=True)

            # forward pass
            output = model(data)
            probs = torch.softmax(output, dim=1)
            pred_labels = torch.argmax(probs, dim=1)

            # calc dice for each sample in batch
            for i in range(data.size(0)):
                sample_dice = calc_dice_score(
                    pred_labels[i:i+1], target[i:i+1], NUM_CLASSES
                )
                test_dice_scores.append(sample_dice.item())

                # calc per-class dice scores
                for class_idx in range(NUM_CLASSES):
                    pred_class = (pred_labels[i] == class_idx).float()
                    target_class = (target[i] == class_idx).float()

                    intersection = torch.sum(pred_class * target_class)
                    union = torch.sum(pred_class) + torch.sum(target_class)

                    if union > 0:
                        dice = (2.0 * intersection) / union
                        class_dice_scores[class_idx].append(dice.item())

    # calc final metrics
    final_dice = np.mean(test_dice_scores)
    print(f"\nfinal test dice score: {final_dice:.4f}")

    # per-class dice scores
    class_names = ['background', 'bladder',
                   'body', 'bone', 'rectum', 'prostate']
    for i, class_name in enumerate(class_names):
        if class_dice_scores[i]:
            class_dice = np.mean(class_dice_scores[i])
            print(f"{class_name} dice: {class_dice:.4f}")
        else:
            print(f"{class_name} dice: N/A (no samples)")

    # check if minimum requirement is met
    if final_dice >= 0.7:
        print(f"\nSUCCESS: Dice score {final_dice:.4f} >= 0.7 requirement :)")
    else:
        print(f"\nFAILED: Dice score {final_dice:.4f} < 0.7 requirement :(")

    # PLOTTING ####################################################################

    print("\nplotting results...")

    # create plots directory
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)

    # plot training curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('training loss')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(val_dice_scores)
    plt.title('validation dice score')
    plt.xlabel('epoch')
    plt.ylabel('dice score')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(plots_dir / 'training_curves.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    # plot per-class dice scores
    plt.figure(figsize=(10, 6))
    class_dice_means = [
        np.mean(scores) if scores else 0 for scores in class_dice_scores]
    plt.bar(class_names, class_dice_means)
    plt.title('per-class dice scores')
    plt.ylabel('dice score')
    plt.xticks(rotation=45)
    plt.axhline(y=0.7, color='r', linestyle='--',
                label='minimum requirement (0.7)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / 'per_class_dice.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\ntraining completed!")
    print(f"best validation dice: {best_dice:.4f}")
    print(f"final test dice: {final_dice:.4f}")


if __name__ == '__main__':
    train()
