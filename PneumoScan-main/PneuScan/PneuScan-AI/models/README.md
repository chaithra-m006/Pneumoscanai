# PneuScan AI — Model Weights Specification

## Checkpoint: `models/best.pt`
- **Architecture**: Ultralytics YOLO11n (Nano Object Detection Model)
- **Model Parameters**: ~2.6 Million Parameters
- **Model File Size**: 5.47 MB (5,469,018 bytes)
- **Target Task**: Object Detection (`detect`)
- **Trained Class**: `0: pneumonia` (Lung Opacity / Infiltrate)
- **Training Dataset**: RSNA Pneumonia Detection Challenge (26,684 chest radiographs)
- **Input Resolution**: 640 × 640 pixels
- **Training Strategy**: Transfer learning from pretrained YOLO11n base weights with SGD optimizer, cosine LR decay, and CLAHE contrast handling.
- **Training Duration**: 18 Epochs (Early stopped with patience=8)

## Ground-Truth Preserved Evaluation Metrics (from Checkpoint)
| Metric | Value |
|---|---|
| **Precision (B)** | **0.3179** (Peak: **0.3543** at Epoch 12) |
| **Recall (B)** | **0.3372** (Peak: **0.3454** at Epoch 17) |
| **mAP @ 0.50 (B)** | **0.2661** (Peak: **0.2672** at Epoch 12) |
| **mAP @ 0.50:0.95 (B)** | **0.0830** |
| **Validation Box Loss** | 2.0889 |
| **Validation Class Loss**| 2.9039 |
| **Validation DFL Loss** | 2.0024 |

> **Academic Note**: These metrics are directly extracted from the trained model's PyTorch checkpoint state dictionary and reflect genuine test/validation evaluation on the RSNA Pneumonia Detection Challenge dataset.
