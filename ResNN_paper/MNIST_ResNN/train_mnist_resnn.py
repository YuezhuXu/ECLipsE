"""Train the paper's ResNN g(z) = A z + B f(z) on MNIST and export it.

f is a feed-forward network 784 -> hidden_dims -> 10 with LeakyReLU(0.01);
A (10 x 784) and B (10 x 10) are linear without bias (paper Eq. (1)).
Inputs are the 28x28 images scaled to [0, 1] (no augmentation, no pooling).

Writes
  datasets/mnist_resnn/lyr06n64_leakyrelu.mat
      weights, biases, A, B, activation, activation_slope_bound, test_accuracy
      (same fields as the random-network datasets)
  datasets/mnist_resnn/mnist_center.mat
      zc (784 x 1), center_test_index, center_label
Trains until the test accuracy reaches target_test_accuracy (at most max_epochs).
Prints the test accuracy and the export check (max |g_mat(z) - model(z)| over
100 test images).
Run:  python train_mnist_resnn.py   (needs torch, torchvision, scipy)
"""
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Settings
hidden_dims = [64, 64, 64, 64, 64]      # 5 hidden layers of 64 -> N = 6 weight matrices
target_test_accuracy = 0.98            # train until the test accuracy reaches this
max_epochs = 200                        # stop without exporting if not reached by then
batch_size = 128
learning_rate = 1e-3
seed = 0
center_test_index = 0                   # the single center: first MNIST test image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "MNIST"
EXPORT_DIR = ROOT / "datasets" / "mnist_resnn"
EXPORT_NAME = f"lyr{len(hidden_dims) + 1:02d}n{hidden_dims[0]:02d}_leakyrelu.mat"


class ResNN(nn.Module):
    def __init__(self, hidden_dims):
        super().__init__()
        dims = [784, *hidden_dims, 10]
        layers = []
        for i in range(len(dims) - 2):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.LeakyReLU(0.01)]
        layers += [nn.Linear(dims[-2], dims[-1])]
        self.branch = nn.Sequential(*layers)
        self.A = nn.Linear(784, 10, bias=False)
        self.B = nn.Linear(10, 10, bias=False)

    def forward(self, x):
        x = x.flatten(1)
        return self.A(x) + self.B(self.branch(x))


torch.manual_seed(seed)
np.random.seed(seed)
to_tensor = transforms.ToTensor()                            # scales to [0, 1]
train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=to_tensor)
test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=to_tensor)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)

model = ResNN(hidden_dims)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(1, max_epochs + 1):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        correct = sum((model(x).argmax(1) == y).sum().item() for x, y in test_loader)
    test_accuracy = correct / len(test_set)
    print(f"epoch {epoch:2d} | test accuracy {test_accuracy:.4f}")
    if test_accuracy >= target_test_accuracy:
        break

if test_accuracy < target_test_accuracy:
    raise SystemExit(f"Test accuracy {test_accuracy:.4f} below {target_test_accuracy} after {max_epochs} epochs; not exported.")

# Export in the format of the random-network datasets
linears = [m for m in model.branch if isinstance(m, nn.Linear)]
weights = [m.weight.detach().double().numpy() for m in linears]
biases = [m.bias.detach().double().numpy().reshape(-1, 1) for m in linears]
A = model.A.weight.detach().double().numpy()
B = model.B.weight.detach().double().numpy()
weights_cell = np.empty((1, len(weights)), dtype=object)
biases_cell = np.empty((1, len(biases)), dtype=object)
for i in range(len(weights)):
    weights_cell[0, i] = weights[i]
    biases_cell[0, i] = biases[i]

EXPORT_DIR.mkdir(parents=True, exist_ok=True)
sio.savemat(EXPORT_DIR / EXPORT_NAME, {
    "weights": weights_cell, "biases": biases_cell, "A": A, "B": B,
    "activation": "leakyrelu", "activation_slope_bound": 1.0,
    "test_accuracy": test_accuracy, "hidden_dims": np.array(hidden_dims, dtype=float)})

zc, label = test_set[center_test_index]
sio.savemat(EXPORT_DIR / "mnist_center.mat", {
    "zc": zc.reshape(-1, 1).double().numpy(),
    "center_test_index": center_test_index, "center_label": label})

# Export check: g from the saved matrices vs. the model
saved = sio.loadmat(EXPORT_DIR / EXPORT_NAME)
W = list(saved["weights"].ravel())
b = list(saved["biases"].ravel())
x_test = torch.stack([test_set[i][0] for i in range(100)]).flatten(1)
with torch.no_grad():
    model_output = model(x_test).double().numpy().T                      # 10 x 100
z = x_test.double().numpy().T                                             # 784 x 100
u = z
for i in range(len(W) - 1):
    v = W[i] @ u + b[i]
    u = np.maximum(v, 0.01 * v)
g = saved["A"] @ z + saved["B"] @ (W[-1] @ u + b[-1])
max_error = np.max(np.abs(g - model_output))
print(f"test accuracy {test_accuracy:.4f}")
print(f"export check: max |g_mat(z) - model(z)| over 100 test images = {max_error:.3e} "
      f"(max |output| = {np.max(np.abs(model_output)):.3e})")
with torch.no_grad():
    predicted = int(model(zc.unsqueeze(0)).argmax())
print(f"center: test index {center_test_index}, label {label}, predicted {predicted}")
print(f"saved {EXPORT_DIR / EXPORT_NAME} and {EXPORT_DIR / 'mnist_center.mat'}")
