import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from modules import UNet3D
from dataset import Dataset
from utils import calc_dice_score, calc_mean_surface_distance, calc_hausdorff_distance


def load_model(checkpoint_path: str, device: torch.device,
               in_channels: int = 1, num_classes: int = 6, init_features: int = 16) -> UNet3D:
    """
    load a trained UNet3D model from checkpoint directory

    Args:
        checkpoint_path: path to model checkpoint (.pth file)
        device: device to load model on
        in_channels: number of input channels
        num_classes: number of output classes
        init_features: initial feature channels

    Returns:
        loaded UNet3D model
    """
    model = UNet3D(
        in_channels=in_channels,
        num_classes=num_classes,
        init_features=init_features
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()  # set to evaluation mode

    return model


def predict_volume(model: UNet3D, volume: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    predict segmentation for a single 3D volume

    Args:
        model: trained UNet3D model
        volume: input volume tensor (1, 1, H, W, D) or (1, H, W, D)
        device: device to run inference on

    Returns:
        predicted segmentation labels (H, W, D)
    """
    model.eval()

    # ensure correct shape: (batch_size, channels, H, W, D)
    if volume.dim() == 4:
        volume = volume.unsqueeze(0).unsqueeze(0)
    elif volume.dim() == 5 and volume.size(1) != 1:
        volume = volume.unsqueeze(1)

    volume = volume.to(device)

    with torch.no_grad():
        # forward pass
        outputs = model(volume)
        # handle tuple outputs from deep supervision (use final output for inference)
        if isinstance(outputs, (tuple, list)):
            output = outputs[0]  # use final output for inference
        else:
            output = outputs
        probs = torch.softmax(output, dim=1)
        pred_labels = torch.argmax(probs, dim=1)

    # return prediction for first (and only) batch item
    return pred_labels[0].cpu()


def visualise_prediction(mr_volume: np.ndarray, pred_labels: np.ndarray,
                         true_labels: np.ndarray, save_path: Path = None,
                         slice_indices: list = None):
    """
    visualise segmentation predictions by showing 2D slices from the 3D volume

    Args:
        mr_volume: input MR image volume (H, W, D)
        pred_labels: predicted segmentation labels (H, W, D)
        true_labels: ground truth segmentation labels (H, W, D)
        save_path: optional path to save figure
        slice_indices: optional list of slice indices to display (default: middle slices)
    """
    H, W, D = mr_volume.shape

    # default to middle slices in each dimension if not specified
    if slice_indices is None:
        slice_indices = [H//4, H//2, 3*H//4]

    # create subplot for visualisation
    num_slices = len(slice_indices)
    fig, axes = plt.subplots(num_slices, 3, figsize=(15, 5*num_slices))

    if num_slices == 1:
        axes = axes.reshape(1, -1)

    for idx, slice_idx in enumerate(slice_indices):
        if slice_idx >= H:
            slice_idx = H - 1

        # extract axial slice (H-x plane)
        slice_mr = mr_volume[slice_idx, :, :]
        slice_pred = pred_labels[slice_idx, :, :]
        slice_true = true_labels[slice_idx, :, :]

        # plot input MR image
        axes[idx, 0].imshow(slice_mr, cmap='gray')
        axes[idx, 0].set_title(f'Input MR (slice {slice_idx})')
        axes[idx, 0].axis('off')

        # plot ground truth overlay
        axes[idx, 1].imshow(slice_mr, cmap='gray', alpha=0.5)
        overlay_true = np.zeros_like(slice_true)
        for class_idx in range(1, 6):  # skip background
            overlay_true[slice_true == class_idx] = class_idx
        axes[idx, 1].imshow(overlay_true, alpha=0.5,
                            cmap='tab10', vmin=0, vmax=5)
        axes[idx, 1].set_title(f'Ground Truth (slice {slice_idx})')
        axes[idx, 1].axis('off')

        # plot prediction overlay
        axes[idx, 2].imshow(slice_mr, cmap='gray', alpha=0.5)
        overlay_pred = np.zeros_like(slice_pred)
        for class_idx in range(1, 6):  # skip background
            overlay_pred[slice_pred == class_idx] = class_idx
        axes[idx, 2].imshow(overlay_pred, alpha=0.5,
                            cmap='tab10', vmin=0, vmax=5)
        axes[idx, 2].set_title(f'Prediction (slice {slice_idx})')
        axes[idx, 2].axis('off')

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"visualisation saved to {save_path}")

    plt.show()


def evaluate_predictions(pred_labels: torch.Tensor, true_labels: torch.Tensor,
                         num_classes: int = 6, spacing=(1.68, 1.68, 1.56)) -> dict:
    """
    calculate evaluation metrics for predictions

    Args:
        pred_labels: predicted labels tensor (H, W, D) or (batch, H, W, D)
        true_labels: ground truth labels tensor (H, W, D) or (batch, H, W, D)
        num_classes: number of classes
        spacing: voxel spacing in mm (dx, dy, dz). Default values (1.68, 1.68, 1.56) 
                 are the average voxel size from the dataset (Dowling & Greer, 2021)

    Returns:
        dictionary with dice scores, MSD, and HD per class and overall
    """
    # ensure tensor format
    if isinstance(pred_labels, np.ndarray):
        pred_labels = torch.from_numpy(pred_labels).long()
    if isinstance(true_labels, np.ndarray):
        true_labels = torch.from_numpy(true_labels).long()

    # add batch dimension if needed
    if pred_labels.dim() == 3:
        pred_labels = pred_labels.unsqueeze(0)
    if true_labels.dim() == 3:
        true_labels = true_labels.unsqueeze(0)

    # calc overall dice score
    overall_dice = calc_dice_score(pred_labels, true_labels, num_classes)

    # calc per-class dice scores
    class_names = ['background', 'bladder',
                   'body', 'bone', 'rectum', 'prostate']
    class_dice_scores = {}

    for class_idx in range(num_classes):
        pred_class = (pred_labels == class_idx).float()
        target_class = (true_labels == class_idx).float()

        intersection = torch.sum(pred_class * target_class)
        union = torch.sum(pred_class) + torch.sum(target_class)

        if union > 0:
            dice = (2.0 * intersection) / union
            class_dice_scores[class_names[class_idx]] = dice.item()
        else:
            class_dice_scores[class_names[class_idx]] = 0.0

    # calc mean surface distance and hausdorff distance
    msd_dict = calc_mean_surface_distance(
        pred_labels, true_labels, num_classes, spacing)
    hd_dict = calc_hausdorff_distance(
        pred_labels, true_labels, num_classes, spacing)

    return {
        'overall_dice': overall_dice.item(),
        'per_class_dice': class_dice_scores,
        'per_class_msd': msd_dict,
        'per_class_hd': hd_dict
    }


def main():
    """
    main prediction pipeline
    """
    print("3D UNet Prediction Script")

    # configuration
    CHECKPOINT_PATH = Path("checkpoints/unet3d_best.pth")
    DATA_PATH = "data"
    INIT_FEATURES = 16  # must match training configuration
    NUM_CLASSES = 6
    IN_CHANNELS = 1

    # device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nusing device: {device}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name()}")

    # check checkpoint exists
    if not CHECKPOINT_PATH.exists():
        print(f"\nerror: checkpoint not found at {CHECKPOINT_PATH}")
        print("please train a model first using train.py")
        return

    # load model
    print(f"\nloading model from {CHECKPOINT_PATH}...")
    model = load_model(
        str(CHECKPOINT_PATH),
        device,
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        init_features=INIT_FEATURES
    )
    print("model loaded successfully!")

    # load test data
    print(f"\nloading test data from {DATA_PATH}...")
    dataset = Dataset(DATA_PATH)
    _, test_cases = dataset.create_train_test_split(test_ratio=0.2)
    test_mr, test_labels = dataset.load_images_3D(
        case_ids=test_cases,
        normImage=True,
        orient=True
    )

    print(f"loaded {len(test_mr)} test volumes")

    # create output directory
    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)

    # run prediction on a few sample volumes
    # process first 3 samples for visualisation
    num_samples = min(3, len(test_mr))
    print(f"\nrunning prediction on {num_samples} sample volumes...")

    all_results = []

    for sample_idx in range(num_samples):
        print(f"\nprocessing sample {sample_idx + 1}/{num_samples}...")

        # get volume and labels
        volume = test_mr[sample_idx]
        true_labels = test_labels[sample_idx]

        # convert to tensor
        volume_tensor = torch.FloatTensor(volume).unsqueeze(0).unsqueeze(0)

        # forward pass
        pred_labels = predict_volume(model, volume_tensor, device)
        pred_labels_np = pred_labels.numpy()

        # evaluate predictions
        results = evaluate_predictions(
            pred_labels.unsqueeze(0),
            torch.LongTensor(true_labels).unsqueeze(0),
            NUM_CLASSES
        )

        all_results.append(results)

        # print results
        print(f"\noverall dice score: {results['overall_dice']:.4f}")
        print("\nper-class metrics:")
        for class_name in results['per_class_dice'].keys():
            dice = results['per_class_dice'][class_name]
            msd = results['per_class_msd'][class_name]
            hd = results['per_class_hd'][class_name]
            # handle inf values for MSD/HD
            msd_str = f"{msd:.4f}" if msd != float('inf') else "inf"
            hd_str = f"{hd:.4f}" if hd != float('inf') else "inf"
            print(
                f"  {class_name}: dice={dice:.4f}, msd={msd_str}mm, hd={hd_str}mm")

        # visualise predictions
        vis_path = output_dir / f"prediction_sample_{sample_idx + 1}.png"
        visualise_prediction(
            volume,
            pred_labels_np,
            true_labels,
            save_path=vis_path
        )

    # evaluate predictions

    # calc average metrics across all samples
    if len(all_results) > 1:
        print("\naverage results across all samples:")

        avg_overall = np.mean([r['overall_dice'] for r in all_results])
        print(f"\naverage overall dice: {avg_overall:.4f}")

        print("\naverage per-class metrics:")
        for class_name in all_results[0]['per_class_dice'].keys():
            avg_dice = np.mean([r['per_class_dice'][class_name]
                               for r in all_results])
            # compute average MSD/HD (skip inf values)
            msd_values = [r['per_class_msd'][class_name] for r in all_results]
            hd_values = [r['per_class_hd'][class_name] for r in all_results]
            avg_msd = np.mean([v for v in msd_values if v != float('inf')]) if any(
                v != float('inf') for v in msd_values) else float('inf')
            avg_hd = np.mean([v for v in hd_values if v != float('inf')]) if any(
                v != float('inf') for v in hd_values) else float('inf')
            msd_str = f"{avg_msd:.4f}" if avg_msd != float('inf') else "inf"
            hd_str = f"{avg_hd:.4f}" if avg_hd != float('inf') else "inf"
            print(
                f"  {class_name}: dice={avg_dice:.4f}, msd={msd_str}mm, hd={hd_str}mm")

    print("\nprediction completed!")
    print(f"visualisations saved to {output_dir}")


if __name__ == '__main__':
    main()
