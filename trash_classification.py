import argparse
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18


# =========================================================
# Dataset Download
# =========================================================

def download_trashnet(root_dir: Path) -> Path:

    root_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = root_dir / "dataset-resized"

    if dataset_dir.exists():
        print(f"Using existing dataset at: {dataset_dir}")
        return dataset_dir

    kaggle_cmd = shutil.which("kaggle")

    if not kaggle_cmd:
        raise RuntimeError(
            "Kaggle CLI not found.\n"
            "Install with:\n"
            "pip install kaggle\n\n"
            "Then configure ~/.kaggle/kaggle.json"
        )

    print("Downloading TrashNet dataset...")

    result = subprocess.run(
        [
            kaggle_cmd,
            "datasets",
            "download",
            "-d",
            "feyzazkefe/trashnet",
            "-p",
            str(root_dir),
            "--unzip",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Kaggle download failed.\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Expected dataset folder not found: {dataset_dir}"
        )

    return dataset_dir


# =========================================================
# Custom Corruptions
# =========================================================

class AddGaussianNoise:

    def __init__(self, mean=0.0, std=0.05):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):

        noise = torch.randn_like(tensor) * self.std + self.mean

        tensor = tensor + noise

        return torch.clamp(tensor, 0.0, 1.0)


class RandomOcclusion:

    def __init__(self, occlusion_size=32, p=0.5):
        self.occlusion_size = occlusion_size
        self.p = p

    def __call__(self, tensor):

        if random.random() > self.p:
            return tensor

        _, h, w = tensor.shape

        y = random.randint(
            0,
            max(0, h - self.occlusion_size)
        )

        x = random.randint(
            0,
            max(0, w - self.occlusion_size)
        )

        tensor[:, y:y+self.occlusion_size, x:x+self.occlusion_size] = 0.0

        return tensor


# =========================================================
# Data Transforms
# =========================================================

def build_transforms(augment=False):

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    # -----------------------------------------------------
    # Baseline training transforms
    # -----------------------------------------------------

    train_transforms = [
        transforms.Resize((224, 224)),
    ]

    # -----------------------------------------------------
    # Augmented training transforms
    # -----------------------------------------------------

    if augment:

        train_transforms += [

            transforms.RandomHorizontalFlip(p=0.5),

            transforms.RandomRotation(8),

            transforms.ColorJitter(
                brightness=0.12,
                contrast=0.12,
                saturation=0.08,
                hue=0.01,
            ),

            transforms.RandomAffine(
                degrees=5,
                translate=(0.04, 0.04),
                scale=(0.95, 1.05),
            ),
        ]
    
    # -----------------------------------------------------
    # Tensor conversion
    # -----------------------------------------------------

    train_transforms += [
        transforms.ToTensor(),
    ]

    if augment:
        train_transforms += [
        normalize,
    ]

    train_transform = transforms.Compose(train_transforms)

    # -----------------------------------------------------
    # Clean evaluation transform
    # -----------------------------------------------------

    test_clean_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    # -----------------------------------------------------
    # Corrupted evaluation transform
    # -----------------------------------------------------

    test_corrupted_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.08,
        hue=0.01,
    ),

    transforms.GaussianBlur(
        kernel_size=3,
        sigma=(0.1, 0.6),
    ),

    transforms.ToTensor(),

    AddGaussianNoise(std=0.04),

    RandomOcclusion(
        occlusion_size=24,
        p=0.35,
    ),

    normalize,
])

    return (
        train_transform,
        test_clean_transform,
        test_corrupted_transform,
    )


# =========================================================
# Dataset Splitting
# =========================================================

def split_dataset(
    root: Path,
    train_split: float,
    seed: int,
):

    dataset = ImageFolder(root=root)

    indices = list(range(len(dataset)))

    random.Random(seed).shuffle(indices)

    split_idx = int(train_split * len(indices))

    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    return (
        train_indices,
        test_indices,
        dataset.classes,
    )


# =========================================================
# Dataloaders
# =========================================================

def make_dataloaders(
    dataset_root,
    train_indices,
    test_indices,
    batch_size,
    train_transform,
    test_clean_transform,
    test_corrupted_transform,
):

    train_dataset = Subset(
        ImageFolder(
            root=dataset_root,
            transform=train_transform,
        ),
        train_indices,
    )

    clean_dataset = Subset(
        ImageFolder(
            root=dataset_root,
            transform=test_clean_transform,
        ),
        test_indices,
    )

    corrupted_dataset = Subset(
        ImageFolder(
            root=dataset_root,
            transform=test_corrupted_transform,
        ),
        test_indices,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
    )

    clean_loader = DataLoader(
        clean_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    corrupted_loader = DataLoader(
        corrupted_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    return (
        train_loader,
        clean_loader,
        corrupted_loader,
    )


# =========================================================
# Model
# =========================================================

def build_model(device, class_weights, lr=1e-3):

    weights = ResNet18_Weights.DEFAULT

    model = resnet18(weights=weights)

    # -----------------------------------------------------
    # Freeze backbone
    # -----------------------------------------------------

    for param in model.parameters():
        param.requires_grad = False

    # -----------------------------------------------------
    # Unfreeze layer4 + fc
    # -----------------------------------------------------

    for name, param in model.named_parameters():

        if "layer4" in name or "fc" in name:
            param.requires_grad = True

    # -----------------------------------------------------
    # Replace classifier
    # -----------------------------------------------------

    model.fc = nn.Linear(
        model.fc.in_features,
        6,
    )

    model = model.to(device)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

    return model, optimizer, criterion


# =========================================================
# Evaluation
# =========================================================

def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)

            preds = outputs.argmax(dim=1)

            correct += (preds == y).sum().item()

            total += y.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    accuracy = correct / total

    return (
        accuracy,
        all_preds,
        all_labels,
    )


# =========================================================
# Confusion Matrix Plot
# =========================================================

def plot_confusion_matrix(
    cm,
    class_names,
    output_path,
    title,
):

    plt.figure(figsize=(8, 6))

    plt.imshow(
        cm,
        interpolation="nearest",
        cmap=plt.cm.Blues,
    )

    plt.title(title)

    plt.colorbar()

    tick_marks = np.arange(len(class_names))

    plt.xticks(
        tick_marks,
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        tick_marks,
        class_names,
    )

    thresh = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    plt.tight_layout()

    plt.savefig(
        output_path,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved confusion matrix to {output_path}")


# =========================================================
# Plot Training Curves
# =========================================================

def plot_metrics(results_map, output_dir):

    plt.figure(figsize=(10, 5))

    for label, results in results_map.items():

        epochs = range(
            1,
            len(results["train_loss"]) + 1,
        )

        plt.plot(
            epochs,
            results["clean_acc"],
            label=f"{label} clean",
        )

        plt.plot(
            epochs,
            results["corrupted_acc"],
            label=f"{label} corrupted",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model Performance")

    plt.legend()

    plt.grid(True)

    output_path = output_dir / "training_curves.png"

    plt.savefig(
        output_path,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved training curves to {output_path}")


# =========================================================
# Training Experiment
# =========================================================

def run_experiment(
    label,
    dataset_root,
    train_indices,
    test_indices,
    args,
    device,
    class_weights,
    train_transform,
    test_clean_transform,
    test_corrupted_transform,
):


    print(f"\n===== Running {label} experiment =====")

    (
        train_loader,
        clean_loader,
        corrupted_loader,
    ) = make_dataloaders(
        dataset_root,
        train_indices,
        test_indices,
        args.batch_size,
        train_transform,
        test_clean_transform,
        test_corrupted_transform,
    )

    model, optimizer, criterion = build_model(
        device,
        class_weights,
        lr=args.lr,
    )

    history = {
        "train_loss": [],
        "clean_acc": [],
        "corrupted_acc": [],
    }

    best_corr_acc = 0.0

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = output_dir / f"best_{label}.pth"

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        model.train()

        running_loss = 0.0

        start_time = time.time()

        for i, (x, y) in enumerate(train_loader, start=1):

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(x)

            loss = criterion(outputs, y)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / i

        clean_acc, _, _ = evaluate(
            model,
            clean_loader,
            device,
        )

        corrupted_acc, _, _ = evaluate(
            model,
            corrupted_loader,
            device,
        )

        history["train_loss"].append(epoch_loss)
        history["clean_acc"].append(clean_acc)
        history["corrupted_acc"].append(corrupted_acc)

        print(
            f"{label} Epoch {epoch}/{args.epochs} | "
            f"Loss={epoch_loss:.4f} | "
            f"Clean={clean_acc:.4f} | "
            f"Corrupted={corrupted_acc:.4f} | "
            f"Time={time.time()-start_time:.1f}s"
        )

        # -------------------------------------------------
        # Save best model
        # -------------------------------------------------

        if corrupted_acc > best_corr_acc:

            best_corr_acc = corrupted_acc

            torch.save(
                model.state_dict(),
                best_model_path,
            )

    # -----------------------------------------------------
    # Load best model
    # -----------------------------------------------------

    model.load_state_dict(
        torch.load(best_model_path)
    )

    # -----------------------------------------------------
    # Final evaluation
    # -----------------------------------------------------

    clean_acc, clean_preds, clean_labels = evaluate(
        model,
        clean_loader,
        device,
    )

    corr_acc, corr_preds, corr_labels = evaluate(
        model,
        corrupted_loader,
        device,
    )

    # -----------------------------------------------------
    # Confusion matrices
    # -----------------------------------------------------

    cm_clean = confusion_matrix(
        clean_labels,
        clean_preds,
    )

    cm_corr = confusion_matrix(
        corr_labels,
        corr_preds,
    )

    plot_confusion_matrix(
        cm_clean,
        args.class_names,
        output_dir / f"cm_{label}_clean.png",
        f"{label} Clean Confusion Matrix",
    )

    plot_confusion_matrix(
        cm_corr,
        args.class_names,
        output_dir / f"cm_{label}_corrupted.png",
        f"{label} Corrupted Confusion Matrix",
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            corr_labels,
            corr_preds,
            target_names=args.class_names,
        )
    )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    results = {
        "label": label,
        "clean_accuracy": clean_acc,
        "corrupted_accuracy": corr_acc,
        "best_corrupted_accuracy": best_corr_acc,
        "history": history,
        "class_names": args.class_names,
        "confusion_matrix_clean": cm_clean.tolist(),
        "confusion_matrix_corrupted": cm_corr.tolist(),
    }

    with open(
        output_dir / f"results_{label}.json",
        "w",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    return results


# =========================================================
# Main
# =========================================================

def main(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    dataset_root = download_trashnet(
        Path(args.data_dir)
    )

    (
        train_indices,
        test_indices,
        class_names,
    ) = split_dataset(
        dataset_root,
        train_split=args.train_split,
        seed=args.seed,
    )

    args.class_names = class_names

    # Compute class weights from training set
    full_dataset = ImageFolder(root=dataset_root)

    train_labels = [
        full_dataset.targets[i]
        for i in train_indices
    ]

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=train_labels,
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(device)

    print("Class weights:", class_weights)

    print("Classes:", class_names)

    print(
        f"Train Samples: {len(train_indices)} | "
        f"Test Samples: {len(test_indices)}"
    )

    (
        train_transform_base,
        test_clean_transform,
        test_corrupted_transform,
    ) = build_transforms(augment=False)

    (
        train_transform_aug,
        _,
        _,
    ) = build_transforms(augment=True)

    results_map = {}

    # -----------------------------------------------------
    # Baseline
    # -----------------------------------------------------

    if args.run_mode in ("baseline", "both"):

        baseline_results = run_experiment(
            "baseline",
            dataset_root,
            train_indices,
            test_indices,
            args,
            device,
            class_weights,
            train_transform_base,
            test_clean_transform,
            test_corrupted_transform,
        )

        results_map["baseline"] = baseline_results["history"]

    # -----------------------------------------------------
    # Augmented
    # -----------------------------------------------------

    if args.run_mode in ("augmented", "both"):

        augmented_results = run_experiment(
            "augmented",
            dataset_root,
            train_indices,
            test_indices,
            args,
            device,
            class_weights,
            train_transform_aug,
            test_clean_transform,
            test_corrupted_transform,
        )

        results_map["augmented"] = augmented_results["history"]

    # -----------------------------------------------------
    # Plot comparison
    # -----------------------------------------------------

    if results_map:

        plot_metrics(
            results_map,
            Path(args.output),
        )

    # -----------------------------------------------------
    # Save combined comparison
    # -----------------------------------------------------

    if args.run_mode == "both":

        combined_results = {
            "baseline": baseline_results,
            "augmented": augmented_results,
        }

        with open(
            Path(args.output) / "results_comparison.json",
            "w",
        ) as f:

            json.dump(
                combined_results,
                f,
                indent=2,
            )

        print(
            f"Saved comparison results to "
            f"{Path(args.output) / 'results_comparison.json'}"
        )


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="TrashNet Robust Classification"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="./out",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--run-mode",
        choices=[
            "baseline",
            "augmented",
            "both",
        ],
        default="both",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    main(args)