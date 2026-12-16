"""Demonstrate global and local ResNN bounds from a PyTorch model."""

import torch
from torch import nn

from eclipse_nn import LipConstEstimator


class TinyResNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )
        self.A = nn.Linear(5, 3, bias=False)
        self.B = nn.Linear(3, 3, bias=False)

    def forward(self, value):
        return self.A(value) + self.B(self.branch(value))


def main():
    torch.manual_seed(7)
    model = TinyResNN().double().eval()
    estimator = LipConstEstimator(model=model)

    estimator.model_review()

    center = torch.zeros(5, dtype=torch.float64)
    for algo in ("CF", "Fast", "Acc"):
        global_bound, global_time, global_info = estimator.estimate_resnn_global(
            algo=algo
        )
        local_bound, local_time, local_info = estimator.estimate_resnn_local(
            center=center,
            epsilon=0.1,
            algo=algo,
        )
        print(
            f"{algo:4s} | global {global_bound:.6f} "
            f"({global_time:.4f}s, {global_info['variant']}) "
            f"| local {local_bound:.6f} "
            f"({local_time:.4f}s, {local_info['variant']})"
        )


if __name__ == "__main__":
    main()
