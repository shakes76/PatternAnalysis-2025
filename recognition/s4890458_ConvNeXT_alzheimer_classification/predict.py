import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix

from modules import CustomConvNeXtOptemised
from dataset import ADNIDataset
import torchvision.transforms as T


@torch.no_grad()
def evaluate_simple(model, loader, device, threshold=0.5, bce=True):
    model.eval()
    y_true, y_pred = [], []

    for X, y in loader:
        X = X.to(device)
        logits = model(X)
        if bce:
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs >= threshold).int()
        else:
            preds = torch.argmax(logits, dim=1)

        y_true.extend(y.numpy())
        y_pred.extend(preds.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return acc, cm


def print_confusion_matrix(cm):
    print("\nConfusion Matrix:")
    print("            Predicted")
    print("True        NC     AD")
    print(f"NC          {cm[0,0]:<6} {cm[0,1]:<6}")
    print(f"AD          {cm[1,0]:<6} {cm[1,1]:<6}")


def main():
    parser = argparse.ArgumentParser(description='Predict/evaluate with trained model')
    parser.add_argument('--data_dir', required=True, help='Root containing AD_NC/test')
    parser.add_argument('--ckpt', default='checkpoints/best_model.pth')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    eval_tfms = T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((224, 224)),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    test_ds = ADNIDataset(args.data_dir, split='test', transform=eval_tfms, rgb=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    # Instantiate model (custom only): try BCE head first, else 2-class CE head
    model_bce = CustomConvNeXtOptemised(num_classes=1)
    model_ce = CustomConvNeXtOptemised(num_classes=2)
    try:
        try:
            state = torch.load(args.ckpt, map_location=device, weights_only=True)  # type: ignore[arg-type]
        except TypeError:
            state = torch.load(args.ckpt, map_location=device)
        model_bce.load_state_dict(state)
        model = model_bce
        bce = True
    except Exception:
        try:
            state = torch.load(args.ckpt, map_location=device, weights_only=True)  # type: ignore[arg-type]
        except TypeError:
            state = torch.load(args.ckpt, map_location=device)
        model_ce.load_state_dict(state)
        model = model_ce
        bce = False

    model = model.to(device).eval()

    acc, cm = evaluate_simple(model, test_loader, device, threshold=0.5, bce=bce)
    print(f"\nAccuracy: {acc:.3f}")
    print_confusion_matrix(cm)


if __name__ == '__main__':
    main()
