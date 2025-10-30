import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset import AlzheimerDataset
from modules import create_model


def load_model(checkpoint_path, device):
    """Load a trained ConvNeXt model from checkpoint.

    Args:
        checkpoint_path (str): Path to a saved checkpoint (.pth).
        device (torch.device): Target device to load the model onto.

    Returns:
        nn.Module: Model in eval mode with loaded weights.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = create_model('convnext_base', num_classes=2, pretrained=True, dropout=0.5)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model


def evaluate_model(model, test_loader, device):
    """Run inference on a test DataLoader and collect predictions.

    Args:
        model (nn.Module): Trained classification model.
        test_loader (DataLoader): Batches of test data.
        device (torch.device): Device for computation.

    Returns:
        Tuple[np.ndarray, np.ndarray]: (predictions, true_labels).
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


def print_confusion_matrix(cm, class_names=['NC', 'AD']):
    """Pretty-print a 2x2 confusion matrix for binary classes.

    Args:
        cm (np.ndarray): Confusion matrix of shape (2, 2).
        class_names (List[str]): Names for classes in order [NC, AD].
    """
    print("\nConfusion Matrix:")
    print("            Predicted")
    print("True        NC     AD")
    print(f"NC          {cm[0,0]:<6} {cm[0,1]:<6}")
    print(f"AD          {cm[1,0]:<6} {cm[1,1]:<6}")


def main():
    """Entry point for simple evaluation on the test split.

    Loads the best checkpoint, builds the test DataLoader, computes accuracy
    and prints a confusion matrix plus per-class accuracies.
    """
    checkpoint_path = 'checkpoints/best_model.pth'
    data_dir = 'data'
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {device}")

    print(f"Loading model from: {checkpoint_path}")
    model = load_model(checkpoint_path, device)

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = AlzheimerDataset(data_dir, split='test', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Test samples: {len(test_dataset)}")

    print("Evaluating...")
    predictions, true_labels = evaluate_model(model, test_loader, device)

    accuracy = accuracy_score(true_labels, predictions)
    cm = confusion_matrix(true_labels, predictions)


    print(f"Test samples: {len(true_labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print_confusion_matrix(cm)

    nc_acc = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
    ad_acc = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0

    print(f"NC accuracy: {nc_acc:.4f}")
    print(f"AD accuracy: {ad_acc:.4f}")


if __name__ == '__main__':
    main()
