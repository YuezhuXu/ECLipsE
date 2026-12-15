import unittest
from pathlib import Path

import numpy as np
from torch import nn

from eclipse_nn import LipConstEstimator


SAMPLE_PATH = (
    Path(__file__).parent
    / "demo"
    / "sampleweights"
    / "npz"
    / "resnn_lyr02n20_elu.npz"
)


class TinyResNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(2, 3),
            nn.ReLU(),
            nn.Linear(3, 2),
        )
        self.A = nn.Linear(2, 2, bias=False)
        self.B = nn.Linear(2, 2, bias=False)

    def forward(self, value):
        return self.A(value) + self.B(self.branch(value))


class ResNNEstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(SAMPLE_PATH, allow_pickle=False) as sample:
            cls.weights = [sample["w1"], sample["w2"]]
            cls.biases = [sample["b1"], sample["b2"]]
            cls.A = sample["A"]
            cls.B = sample["B"]
            cls.center = sample["center"]
            cls.estimator = LipConstEstimator(
                weights=cls.weights,
                biases=cls.biases,
                A=cls.A,
                B=cls.B,
                activation=str(sample["activation"]),
            )

    def test_local_cf_matches_matlab_reference(self):
        bound, _, info = self.estimator.estimate_resnn_local(
            self.center, 0.1, algo="CF"
        )

        self.assertAlmostEqual(bound, 1.412921111, places=7)
        self.assertTrue(info["valid"])
        self.assertIn(info["cf_selected_bound"], info["cf_bounds"])

    def test_local_fast_matches_matlab_reference(self):
        bound, _, info = self.estimator.estimate_resnn_local(
            self.center, 0.1, algo="Fast"
        )

        self.assertAlmostEqual(bound, 1.100198504, places=5)
        self.assertEqual(info["variant"], "Fast")

    def test_multilayer_fast_matches_matlab_reference(self):
        sample_path = SAMPLE_PATH.with_name("resnn_lyr05n40_elu.npz")
        with np.load(sample_path, allow_pickle=False) as sample:
            weights = [sample[f"w{index}"] for index in range(1, 6)]
            biases = [sample[f"b{index}"] for index in range(1, 6)]
            estimator = LipConstEstimator(
                weights=weights,
                biases=biases,
                A=sample["A"],
                B=sample["B"],
                activation=str(sample["activation"]),
            )
            bound, _, info = estimator.estimate_resnn_local(
                sample["center"], 0.1, algo="Fast"
            )

        self.assertAlmostEqual(bound, 1.402982445, places=4)
        self.assertTrue(info["valid"])

    def test_torch_resnn_model_extraction(self):
        estimator = LipConstEstimator(model=TinyResNN().double().eval())

        bound, _, info = estimator.estimate_resnn_global(algo="CF")

        self.assertTrue(np.isfinite(bound))
        self.assertTrue(info["valid"])
        self.assertEqual(estimator.network_type, "ResNN")

    def test_single_affine_branch_is_exact(self):
        weight = np.array([[1.0, 2.0], [-1.0, 0.5]])
        skip = np.eye(2)
        branch = np.eye(2) * 0.25
        estimator = LipConstEstimator(
            weights=[weight],
            A=skip,
            B=branch,
            activation="relu",
        )

        bound, _, info = estimator.estimate_resnn_global(algo="CF")

        self.assertAlmostEqual(bound, np.linalg.norm(skip + branch @ weight, 2))
        self.assertEqual(info["variant"], "ExactAffine")

    def test_multistage_local_bound_covers_sampled_jacobians(self):
        rng = np.random.default_rng(7)
        weights = [
            rng.normal(scale=0.3, size=(3, 2)),
            rng.normal(scale=0.3, size=(3, 3)),
            rng.normal(scale=0.3, size=(2, 3)),
        ]
        biases = [rng.normal(scale=0.1, size=weight.shape[0]) for weight in weights]
        skip = rng.normal(size=(2, 2))
        branch = rng.normal(size=(2, 2))
        estimator = LipConstEstimator(
            weights=weights,
            biases=biases,
            A=skip,
            B=branch,
            activation="tanh",
        )
        bound, _, info = estimator.estimate_resnn_local(
            np.zeros(2), 0.25, algo="Fast"
        )

        sample_rng = np.random.default_rng(18)
        sampled_norms = []
        for _ in range(20):
            point = sample_rng.normal(size=2)
            point *= 0.25 * sample_rng.random() / np.linalg.norm(point)
            first = weights[0] @ point + biases[0]
            first_activation = np.tanh(first)
            second = weights[1] @ first_activation + biases[1]
            jacobian = (
                skip
                + branch
                @ weights[2]
                @ np.diag(1.0 - np.tanh(second) ** 2)
                @ weights[1]
                @ np.diag(1.0 - np.tanh(first) ** 2)
                @ weights[0]
            )
            sampled_norms.append(np.linalg.norm(jacobian, 2))

        self.assertTrue(info["valid"])
        self.assertGreaterEqual(bound + 1e-8, max(sampled_norms))
        self.assertEqual(len(info["stage_history"]), 2)


if __name__ == "__main__":
    unittest.main()
