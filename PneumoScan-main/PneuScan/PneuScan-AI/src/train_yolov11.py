"""
PneuScan AI - YOLO11n Training & Validation Pipeline
---------------------------------------------------
Trains or validates the YOLO11n model on RSNA Pneumonia Detection dataset.

Usage:
  # Validate the existing trained checkpoint:
  python src/train_yolov11.py --val --weights best.pt --data dataset.yaml

  # Run fine-tuning (GPU recommended):
  python src/train_yolov11.py --train --epochs 10 --batch 16 --weights yolo11n.pt
"""

from pathlib import Path
import argparse
import sys
import torch
from ultralytics import YOLO


def validate_model(weights_path, data_yaml_path, imgsz=640, batch=16, device="cpu"):
    """
    Evaluate trained YOLO11n checkpoint on the validation split.
    """
    weights = Path(weights_path)
    data_yaml = Path(data_yaml_path)

    if not weights.exists():
        print(f"[Error] Weights file not found: {weights}")
        return None

    if not data_yaml.exists():
        print(f"[Error] Data configuration file not found: {data_yaml}")
        return None

    print(f"\nEvaluating PneuScan YOLO11n checkpoint: {weights.name}")
    print(f"Data configuration: {data_yaml}")
    print(f"Device: {device} | Image resolution: {imgsz}x{imgsz}")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,
        save_json=False
    )

    print("\n=======================================================")
    print("  PNEUSCAN AI - VALIDATION RESULTS (RSNA PNEUMONIA)")
    print("=======================================================")
    print(f"  Precision (B) : {metrics.box.mp:.4f}")
    print(f"  Recall (B)    : {metrics.box.mr:.4f}")
    print(f"  mAP@0.50 (B)  : {metrics.box.map50:.4f}")
    print(f"  mAP@0.50:0.95 : {metrics.box.map:.4f}")
    print("=======================================================\n")
    return metrics


def train_model(
    data_yaml_path,
    weights_path="yolo11n.pt",
    epochs=10,
    batch=16,
    imgsz=640,
    device=None,
    patience=8,
    project="runs/train",
    name="pneuscan_yolo11n"
):
    """
    Train / Fine-tune YOLO11n on chest radiography dataset.
    """
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    if device == "cpu" and epochs > 3:
        print("\n[WARNING] CUDA is NOT available on this system. Training YOLO11n on CPU will take many hours.")
        print("To proceed safely without freezing your terminal, consider running with --epochs 1 or on Google Colab GPU.")
        confirm = input("Do you wish to continue training on CPU? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Training cancelled by user. Utilizing existing trained best.pt checkpoint.")
            return None

    print("\n=======================================================")
    print("  STARTING PNEUSCAN AI YOLO11n TRAINING")
    print("=======================================================")
    print(f"  Base weights: {weights_path}")
    print(f"  Dataset:      {data_yaml_path}")
    print(f"  Epochs:       {epochs}")
    print(f"  Batch size:   {batch}")
    print(f"  Image size:   {imgsz}")
    print(f"  Device:       {device}")
    print("=======================================================\n")

    model = YOLO(weights_path)

    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        patience=patience,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        save=True,
        project=project,
        name=name,
        verbose=True
    )

    print("\nTraining completed successfully!")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PneuScan AI - YOLO11n Training and Validation CLI")
    parser.add_argument("--train", action="store_true", help="Run model training")
    parser.add_argument("--val", action="store_true", help="Run model validation")
    parser.add_argument("--weights", type=str, default="best.pt", help="Path to YOLO weights (.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu')")

    args = parser.parse_args()

    if args.val:
        validate_model(args.weights, args.data, imgsz=args.imgsz, batch=args.batch, device=args.device or ("0" if torch.cuda.is_available() else "cpu"))
    elif args.train:
        train_model(args.data, weights_path=args.weights, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=args.device)
    else:
        print("Please specify either --val or --train. Run with --help for options.")
