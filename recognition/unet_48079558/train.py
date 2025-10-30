import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from pathlib import Path
import time

from modules import ImprovedUNet, CombinedLoss, dice_coefficient
from dataset import create_data_loaders

DATA_ROOT = "./OASIS"
BATCH_SIZE = 8
NUM_EPOCHS = 5
LEARNING_RATE = .001
WEIGHT_DECAY = .00001
PATIENCE = 10
SAVE_DIR = "./checkpoints"

class Trainer:
    """Trainer class for training and evaluating the UNet model"""

    def __init__(self, model, train_loader, val_loader, test_loader, num_classes,
                 device, save_dir="./checkpoints"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_classes = num_classes
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_dice": [],
            "val_dice": [],
            "train_dice_per_class": [],
            "val_dice_per_class": [],
            "learning_rates": []
        }

        self.best_val_dice = 0
        self.best_epoch = 0

    def train_epoch(self, optimiser, criterion, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0
        all_dice_scores = [[] for _ in range(self.num_classes)]

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        for images, masks, _ in pbar:
            # Setup devices
            images = images.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            optimiser.zero_grad()
            outputs = self.model(images)

            # Calculate loss
            loss = criterion(outputs, masks, self.num_classes)

            # Backpropagate
            loss.backward()
            optimiser.step()

            # Calculate loss
            running_loss += loss.item() * images.size(0)

            with torch.no_grad():  # disable gradient calculation to reduce memory consumption
                dice_scores = dice_coefficient(outputs, masks, self.num_classes)
                for class_id, score in enumerate(dice_scores):
                    all_dice_scores[class_id].append(score)

            # Update current loss and dice in progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "dice": f"{np.mean([np.mean(scores) for scores in all_dice_scores if scores]):.4f}"
            })

        # Completed one epoch, calculate stats
        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_dice_per_class = [np.mean(scores) if scores else 0 for scores in all_dice_scores]
        epoch_dice = np.mean(epoch_dice_per_class)

        return epoch_loss, epoch_dice, epoch_dice_per_class

    def validate_epoch(self, criterion, epoch, phase="Validation"):
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0
        all_dice_scores = [[] for _ in range(self.num_classes)]

        loader = self.val_loader if phase == "Validation" else self.test_loader

        with torch.no_grad():  # disable gradient calculation, not needed for validation
            pbar = tqdm(loader, desc=f"Epoch {epoch} [{phase}]")
            for images, masks, _ in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)

                # Forward pass
                outputs = self.model(images)

                # Calculate loss
                loss = criterion(outputs, masks, self.num_classes)
                running_loss += loss.item() * images.size(0)

                # Calculate Dice scores
                dice_scores = dice_coefficient(outputs, masks, self.num_classes)
                for cls_idx, score in enumerate(dice_scores):
                    all_dice_scores[cls_idx].append(score)

                # Update current loss and dice in progress bar
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "dice": f"{np.mean([np.mean(scores) for scores in all_dice_scores if scores]):.4f}"
                })

        # Calculate epoch stats
        epoch_loss = running_loss / len(loader.dataset)
        epoch_dice_per_class = [np.mean(scores) if scores else 0 for scores in all_dice_scores]
        epoch_dice = np.mean(epoch_dice_per_class)

        return epoch_loss, epoch_dice, epoch_dice_per_class

    def train(self, num_epochs=100, learning_rate=.001, weight_decay=.00001,
              patience=10, min_delta=.0001):
        """
        Train the model

        Args:
            num_epochs: Maximum number of epochs
            learning_rate: Initial learning rate
            weight_decay: Weight decay for regularisation
            patience: Early stopping patience
            min_delta: Minimum improvement for early stopping
        """
        print(f"\n=================")
        print(f"Starting Training")
        print(f"=================")
        print(f"Device: {self.device}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"Weight decay: {weight_decay}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"=================\n")

        # Loss function and optimiser
        criterion = CombinedLoss(dice_weight=0.7, ce_weight=0.3)
        optimiser = optim.AdamW(self.model.parameters(), lr=learning_rate,
                                weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimiser, T_max=num_epochs, eta_min=.000001)

        # Early stopping
        epochs_without_improvement = 0
        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_dice, train_dice_per_class = self.train_epoch(
                optimiser, criterion, epoch
            )

            # Validate
            val_loss, val_dice, val_dice_per_class = self.validate_epoch(
                criterion, epoch, phase="Validation"
            )

            # Update learning rate
            scheduler.step()
            current_lr = optimiser.param_groups[0]["lr"]

            # Save history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_dice"].append(train_dice)
            self.history["val_dice"].append(val_dice)
            self.history["train_dice_per_class"].append(train_dice_per_class)
            self.history["val_dice_per_class"].append(val_dice_per_class)
            self.history["learning_rates"].append(current_lr)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
            print(f"Val   Loss:   {val_loss:.4f} | Val   Dice:   {val_dice:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            print(f"Per-class Dice (Val): {[f"{d:.4f}" for d in val_dice_per_class]}")

            # Check for improvement
            if val_dice > self.best_val_dice + min_delta:
                self.best_val_dice = val_dice
                self.best_epoch = epoch
                epochs_without_improvement = 0

                # Save best model
                self.save_checkpoint(epoch, optimiser, is_best=True)
                print(f"New best model saved, Dice: {val_dice:.4f}")
            else:
                epochs_without_improvement += 1
                print(f"No improvement for {epochs_without_improvement} epochs")

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, optimiser, is_best=False)

            # Stop early if model stops improving
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                print(f"Best validation Dice: {self.best_val_dice:.4f} at epoch {self.best_epoch}")
                break

            print("-" * 60)

        # Training complete
        training_time = time.time() - start_time
        print(f"\n==================")
        print(f"Training Complete!")
        print(f"==================")
        print(f"Total training time: {training_time / 60:.2f} minutes")
        print(f"Best validation Dice: {self.best_val_dice:.4f} at epoch {self.best_epoch}")
        print(f"==================\n")

        # Plot training curves
        self.plot_training_curves()

        # Test best model on test set
        print("\nEvaluating on test set")
        self.load_best_model()
        test_results = self.test()

        return test_results

    def test(self):
        """Evaluate on test set"""
        criterion = CombinedLoss()
        test_loss, test_dice, test_dice_per_class = self.validate_epoch(
            criterion, epoch=0, phase="Test"
        )

        print(f"\n============")
        print(f"Test Results")
        print(f"============")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Dice (Mean): {test_dice:.4f}")
        print(f"\nPer-class Dice Scores:")
        for cls_idx, dice_score in enumerate(test_dice_per_class):
            print(f"- Class {cls_idx}: {dice_score:.4f}")

        min_dice = min(test_dice_per_class)
        print(f"\nMinimum Dice Score: {min_dice:.4f}")

        if min_dice >= 0.9:
            print("Target reached: All classes have Dice >= 0.9")
        else:
            print("Target failed: Some classes have Dice < 0.9")

        print(f"============\n")

        # Output test results
        results = {
            "test_loss": test_loss,
            "test_dice_mean": test_dice,
            "test_dice_per_class": test_dice_per_class,
            "min_dice": min_dice,
            "target_achieved": bool(min_dice >= 0.9)
        }

        results_path = self.save_dir / "test_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"Saved test results in {results_path}")

        return results

    def save_checkpoint(self, epoch, optimiser, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimiser_state_dict": optimiser.state_dict(),
            "best_val_dice": self.best_val_dice,
            "history": self.history,
            "num_classes": self.num_classes
        }

        if is_best:
            path = self.save_dir / "best_model.pth"
        else:
            path = self.save_dir / f"checkpoint_epoch_{epoch}.pth"

        torch.save(checkpoint, path)

    def load_best_model(self):
        """Load the best model checkpoint"""
        checkpoint_path = self.save_dir / "best_model.pth"
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded best model from epoch {checkpoint["epoch"]}")
        else:
            print("No best model found")

    def plot_training_curves(self):
        """Plot and save training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        epochs = range(1, len(self.history["train_loss"]) + 1)

        # Loss curves
        axes[0, 0].plot(epochs, self.history["train_loss"], label="Train Loss", linewidth=2)
        axes[0, 0].plot(epochs, self.history["val_loss"], label="Validation Loss", linewidth=2)
        axes[0, 0].set_xlabel("Epoch", fontsize=12)
        axes[0, 0].set_ylabel("Loss", fontsize=12)
        axes[0, 0].set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Dice score curves
        axes[0, 1].plot(epochs, self.history["train_dice"], label="Train Dice", linewidth=2)
        axes[0, 1].plot(epochs, self.history["val_dice"], label="Validation Dice", linewidth=2)
        axes[0, 1].axhline(y=0.9, color="r", linestyle="--", label="Target (0.9)", linewidth=2)
        axes[0, 1].set_xlabel("Epoch", fontsize=12)
        axes[0, 1].set_ylabel("Dice Coefficient", fontsize=12)
        axes[0, 1].set_title("Training and Validation Dice Score", fontsize=14, fontweight="bold")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Per-class validation Dice
        val_dice_per_class_array = np.array(self.history["val_dice_per_class"])
        for cls_idx in range(self.num_classes):
            axes[1, 0].plot(epochs, val_dice_per_class_array[:, cls_idx],
                            label=f"Class {cls_idx}", linewidth=2)
        axes[1, 0].axhline(y=0.9, color="r", linestyle="--", label="Target (0.9)", linewidth=2)
        axes[1, 0].set_xlabel("Epoch", fontsize=12)
        axes[1, 0].set_ylabel("Dice Coefficient", fontsize=12)
        axes[1, 0].set_title("Validation Dice per Class", fontsize=14, fontweight="bold")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Learning rate
        axes[1, 1].plot(epochs, self.history["learning_rates"], linewidth=2, color="orange")
        axes[1, 1].set_xlabel("Epoch", fontsize=12)
        axes[1, 1].set_ylabel("Learning Rate", fontsize=12)
        axes[1, 1].set_title("Learning Rate Schedule", fontsize=14, fontweight="bold")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = self.save_dir / "training_curves.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved training graphs to {plot_path}")
        plt.close()


def main():
    """Main training function"""

    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Metal Performance Shaders) device")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA device")
    else:
        device = torch.device("cpu")
        print("Using CPU device")

    # Create data loaders
    print("Loading datasets...")
    train_loader, val_loader, test_loader, num_classes = create_data_loaders(
        DATA_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=0  # Set to 0 for Apple Silicon
    )

    # Initialise model
    print("\nInitialising Improved UNet model and trainer")
    model = ImprovedUNet(
        in_channels=1,
        num_classes=num_classes,
        base_channels=64
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_dir=SAVE_DIR
    )

    # Train model
    trainer.train(
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE
    )

    print("\nTraining complete")


if __name__ == "__main__":
    main()