"""Export the trained PyTorch model to ONNX and check it matches PyTorch's outputs."""
import numpy as np
import onnxruntime as ort
import torch

from pytorch_train import SmallCNN

model = SmallCNN()
model.load_state_dict(torch.load("runs/pytorch/best.pt", map_location="cpu"))
model.eval()

dummy = torch.randn(1, 3, 32, 32)
torch.onnx.export(
    model, dummy, "runs/pytorch/model.onnx",
    input_names=["image"], output_names=["logits"],
    dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)

batch = torch.randn(8, 3, 32, 32)
with torch.no_grad():
    expected = model(batch).numpy()
session = ort.InferenceSession("runs/pytorch/model.onnx")
actual = session.run(None, {"image": batch.numpy()})[0]

np.testing.assert_allclose(expected, actual, rtol=1e-3, atol=1e-4)
print("ONNX export OK: outputs match PyTorch.")
