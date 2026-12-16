One can generate random FNNs using `generate_random_weights.py`; their weights are stored under this folder.

The `resnn_*.npz` files are converted from the provided MATLAB reference instances. Each archive stores branch matrices as `w1`, `w2`, ... and `b1`, `b2`, ..., plus `A`, `B`, `center`, `activation`, and a default local `epsilon`. Load them with `LipConstEstimator(weights=..., biases=..., A=..., B=..., activation=...)`. The Torch-model walkthrough is [`demo_resnn.py`](../../demo_resnn.py).
