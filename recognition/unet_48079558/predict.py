import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path
import json

from modules import ImprovedUNet, dice_coefficient
from dataset import create_data_loaders

DATA_ROOT = "./OASIS"
MODEL_PATH = "./checkpoints/best_model.pth"
OUTPUT_DIR = "./predictions"
BATCH_SIZE = 8

class Predictor:
    """Class for making predictions with trained model"""

    def __init__(self, model_path, num_classes, device):
        """
        Args:
            model_path: Path to saved model checkpoint
            num_classes: Number of segmentation classes
            device: Device to run inference on
        """
        self.device = device
        self.num_classes = num_classes

        # Load model
        print(f"Loading model from {model_path}")
        self.model = ImprovedUNet(
            in_channels=1,
            num_classes=num_classes,
            base_channels=64
        ).to(device)

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        print(f"Successfully loaded best model from epoch {checkpoint["epoch"]}")
        print(f"Best validation Dice: {checkpoint["best_val_dice"]:.4f}")

    def predict(self, image):
        """
        Make prediction on a single image

        :param image: (1, H, W) tensor or (H, W) numpy array
        :returns:
            prediction: (H, W) numpy array with class predictions
            probabilities: (num_classes, H, W) numpy array with class probabilities
        """
        self.model.eval()

        # Convert to tensor if numpy array
        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float()
            elif image.ndim == 3:
                image = torch.from_numpy(image).unsqueeze(0).float()

        # Add batch dimension if needed
        if image.ndim == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)
            prediction = torch.argmax(probabilities, dim=1)

        # Convert to numpy
        prediction = prediction.cpu().numpy()[0]
        probabilities = probabilities.cpu().numpy()[0]

        return prediction, probabilities

    def predict_batch(self, images):
        """
        Make predictions on a batch of images

        :param images: (B, 1, H, W) tensor

        :returns:
            predictions: (B, H, W) numpy array
            probabilities: (B, num_classes, H, W) numpy array
        """
        self.model.eval()

        images = images.to(self.device)

        with torch.no_grad():
            outputs = self.model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

        return predictions.cpu().numpy(), probabilities.cpu().numpy()


def visualise_predictions(images, masks, predictions, save_path=None, num_samples=5):
    """
    Visualise predictions next to ground truth and overlay errors

    :param images: (B, 1, H, W) tensor or numpy array
    :param masks: (B, H, W) tensor or numpy array - ground truth
    :param predictions: (B, H, W) numpy array - model predictions
    :param save_path: Optional path to save the figure
    :param num_samples: Number of samples to visualise
    """
    # Convert to numpy if needed
    if torch.is_tensor(images):
        images = images.cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.cpu().numpy()

    num_samples = min(num_samples, len(images))

    # Create colour map for segmentation
    colours = ["black", "red", "green", "blue"]
    cmap = ListedColormap(colours)

    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_samples):
        # Original image
        axes[idx, 0].imshow(images[idx, 0], cmap="gray")
        axes[idx, 0].set_title("Input Image", fontsize=12, fontweight="bold")
        axes[idx, 0].axis("off")

        # Ground truth mask
        axes[idx, 1].imshow(masks[idx], cmap=cmap, vmin=0, vmax=predictions.max())
        axes[idx, 1].set_title("Ground Truth", fontsize=12, fontweight="bold")
        axes[idx, 1].axis("off")

        # Prediction
        axes[idx, 2].imshow(predictions[idx], cmap=cmap, vmin=0, vmax=predictions.max())
        axes[idx, 2].set_title("Prediction", fontsize=12, fontweight="bold")
        axes[idx, 2].axis("off")

        # Overlay (errors in red)
        overlay = images[idx, 0].copy()
        error_mask = (masks[idx] != predictions[idx])

        # Create RGB overlay
        overlay_rgb = np.stack([overlay, overlay, overlay], axis=-1)
        overlay_rgb[error_mask, 0] = 1.0  # Red channel for errors
        overlay_rgb[error_mask, 1] = 0.0
        overlay_rgb[error_mask, 2] = 0.0

        axes[idx, 3].imshow(overlay_rgb)
        axes[idx, 3].set_title("Overlay (Errors in Red)", fontsize=12, fontweight="bold")
        axes[idx, 3].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Visualisation saved to {save_path}")

    plt.show()


def visualise_probability_maps(image, probabilities, prediction, mask=None, save_path=None):
    """
    Visualise probability maps for each class

    :param image: (H, W) numpy array - input image
    :param probabilities: (num_classes, H, W) numpy array - class probabilities
    :param prediction: (H, W) numpy array - predicted classes
    :param mask: (H, W) numpy array - ground truth (optional)
    :param save_path: Optional path to save the figure
    """
    num_classes = probabilities.shape[0]

    # Determine grid size
    if mask is not None:
        num_plots = num_classes + 3  # image, mask, prediction, + probability maps
    else:
        num_plots = num_classes + 2  # image, prediction, + probability maps

    cols = 4
    rows = (num_plots + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten()

    plot_idx = 0

    # Original image
    axes[plot_idx].imshow(image, cmap="gray")
    axes[plot_idx].set_title("Input Image", fontsize=12, fontweight="bold")
    axes[plot_idx].axis("off")
    plot_idx += 1

    # Ground truth mask
    if mask is not None:
        axes[plot_idx].imshow(mask, cmap="tab10")
        axes[plot_idx].set_title("Ground Truth", fontsize=12, fontweight="bold")
        axes[plot_idx].axis("off")
        plot_idx += 1

    # Prediction
    axes[plot_idx].imshow(prediction, cmap="tab10")
    axes[plot_idx].set_title("Prediction", fontsize=12, fontweight="bold")
    axes[plot_idx].axis("off")
    plot_idx += 1

    # Probability maps for each class
    for cls_idx in range(num_classes):
        im = axes[plot_idx].imshow(probabilities[cls_idx], cmap="hot", vmin=0, vmax=1)
        axes[plot_idx].set_title(f"Class {cls_idx} Probability", fontsize=12, fontweight="bold")
        axes[plot_idx].axis("off")
        plt.colorbar(im, ax=axes[plot_idx], fraction=0.046, pad=0.04)
        plot_idx += 1

    # Hide unused subplots
    for idx in range(plot_idx, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Probability maps saved to {save_path}")

    plt.show()


def calculate_metrics_per_sample(predictions, masks, num_classes):
    """
    Calculate Dice coefficient for each sample

    :param predictions: (B, H, W) numpy array
    :param masks: (B, H, W) numpy array
    :param num_classes: Number of classes

    :returns:
        List of dictionaries containing per-sample metrics
    """
    metrics = []

    for idx in range(len(predictions)):
        pred = torch.from_numpy(predictions[idx:idx + 1]).long()
        mask = torch.from_numpy(masks[idx:idx + 1]).long()

        # Convert to one-hot for dice calculation
        pred_onehot = torch.nn.functional.one_hot(pred, num_classes=num_classes)
        pred_onehot = pred_onehot.permute(0, 3, 1, 2).float()

        dice_scores = dice_coefficient(pred_onehot, mask, num_classes)

        metrics.append({
            "sample_idx": idx,
            "dice_per_class": dice_scores,
            "mean_dice": np.mean(dice_scores),
            "min_dice": np.min(dice_scores)
        })

    return metrics


def main():
    """Main prediction and visualisation function"""

    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS device")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA device")
    else:
        device = torch.device("cpu")
        print("Using CPU device")

    # Load test data
    print("\nLoading test data")
    _, _, test_loader, num_classes = create_data_loaders(
        DATA_ROOT,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    # Load model
    predictor = Predictor(MODEL_PATH, num_classes, device)

    # Make predictions on test set
    print("\nMaking predictions on test set")
    all_predictions = []
    all_masks = []
    all_images = []
    all_filenames = []

    for images, masks, filenames in test_loader:
        predictions, _ = predictor.predict_batch(images)

        all_predictions.append(predictions)
        all_masks.append(masks.numpy())
        all_images.append(images.numpy())
        all_filenames.extend(filenames)

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_masks = np.concatenate(all_masks, axis=0)
    all_images = np.concatenate(all_images, axis=0)

    print(f"Predicted {len(all_predictions)} test samples")

    # Calculate metrics
    sample_metrics = calculate_metrics_per_sample(all_predictions, all_masks, num_classes)

    # Print summary statistics
    mean_dice_scores = [m["mean_dice"] for m in sample_metrics]
    min_dice_scores = [m["min_dice"] for m in sample_metrics]

    print(f"\n===========================")
    print("Test Set Prediction Summary")
    print(f"===========================")
    print(
        f"Mean Dice (all samples): {np.mean(mean_dice_scores):.4f}")
    print(f"Minimum Dice (worst sample): {np.min(min_dice_scores):.4f}")
    print(f"Maximum Dice (best sample): {np.max(mean_dice_scores):.4f}")

    # Per-class statistics
    print(f"\nPer-class Dice statistics:")
    for cls_idx in range(num_classes):
        cls_dice = [m["dice_per_class"][cls_idx] for m in sample_metrics]
        print(f"  Class {cls_idx}: {np.mean(cls_dice):.4f} ± {np.std(cls_dice):.4f} "
              f"(min: {np.min(cls_dice):.4f}, max: {np.max(cls_dice):.4f})")

    print(f"===========================\n")

    # Save dice metrics
    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(sample_metrics, f, indent=4)
    print(f"Dice data of every sample saved to {metrics_path}")

    # Visualise predictions
    print("\nGenerating visualisations")

    # Visualise random samples
    num_vis_samples = min(5, len(all_images))
    indices = np.random.choice(len(all_images), num_vis_samples, replace=False)

    vis_images = all_images[indices]
    vis_masks = all_masks[indices]
    vis_predictions = all_predictions[indices]

    visualise_predictions(
        vis_images,
        vis_masks,
        vis_predictions,
        save_path=output_dir / "predictions_random_sample.png",
        num_samples=num_vis_samples
    )

    # Visualise best and worst predictions
    best_idx = np.argmax(mean_dice_scores)
    worst_idx = np.argmin(mean_dice_scores)

    print(f"\nBest prediction (sample {best_idx}, Dice: {mean_dice_scores[best_idx]:.4f}):")
    visualise_predictions(
        all_images[best_idx:best_idx + 1],
        all_masks[best_idx:best_idx + 1],
        all_predictions[best_idx:best_idx + 1],
        save_path=output_dir / "best_prediction.png",
        num_samples=1
    )

    print(f"\nWorst prediction (sample {worst_idx}, Dice: {mean_dice_scores[worst_idx]:.4f}):")
    visualise_predictions(
        all_images[worst_idx:worst_idx + 1],
        all_masks[worst_idx:worst_idx + 1],
        all_predictions[worst_idx:worst_idx + 1],
        save_path=output_dir / "worst_prediction.png",
        num_samples=1
    )

    # Visualise probability maps for a sample
    sample_idx = indices[0]
    _, probabilities = predictor.predict(all_images[sample_idx])

    visualise_probability_maps(
        all_images[sample_idx, 0],
        probabilities,
        all_predictions[sample_idx],
        mask=all_masks[sample_idx],
        save_path=output_dir / "probability_maps.png"
    )

    print(f"\nAll visualisations saved to {OUTPUT_DIR}/")
    print("\nPrediction complete")


if __name__ == "__main__":
    main()