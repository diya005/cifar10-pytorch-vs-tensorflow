# CIFAR-10 Classifier: PyTorch vs TensorFlow

The same CNN implemented in both frameworks, trained on identical data splits and seeds,
then compared on accuracy, per-class metrics, parameter count and training time.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python pytorch_train.py --epochs 30     # hand-written training loop
python tf_train.py --epochs 30          # Keras model.fit
python evaluate.py                      # classification reports, confusion matrices, results.md
python export_onnx.py                   # ONNX export + numerical check
```

A GPU helps, but the model is small. For free GPUs, upload the folder to Colab or Kaggle.

## Layout

| File | Purpose |
|---|---|
| `pytorch_train.py` | Model, data loaders, training/validation loop, checkpointing |
| `tf_train.py` | Equivalent Keras model and training |
| `evaluate.py` | Metrics and plots from saved predictions |
| `export_onnx.py` | Export to ONNX and verify against PyTorch |

## Results

_Fill this in after running `evaluate.py` (it writes `results.md`)._

## Next steps (to make this stand out)

1. Replace CIFAR-10 with a custom dataset (plant disease, food, medical images) using `ImageFolder`.
2. Add experiment tracking with MLflow or Weights & Biases.
3. Compare against transfer learning (ResNet18 / EfficientNet) and report the gap.
4. Write 3 to 4 sentences on what you observed: error patterns, overfitting, framework differences.
