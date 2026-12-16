"""Compare the Python ResNN estimates with the MATLAB reference values."""

import numpy as np
from eclipse_nn import LipConstEstimator

NPZ_DIR = "demo/sampleweights/npz"
CENTER = np.array([-8.8, 12.7, -1.1, 20.3, 5.4])

# MATLAB reference (Matlab_implementation/ECLipsE_ResNN): CF, Fast, Acc
REFERENCE = {
    "resnn_lyr02n20_elu": {
        0.1: (1.412921111, 1.100198504, 1.094630587),
        1: (1.413068843, 1.117316592, 1.096652027),
        10: (1.475209365, 1.186356908, 1.123758819),
    },
    "resnn_lyr05n40_elu": {
        0.1: (4.302029281, 1.402982445, 1.378930784),
        1: (4.865333527, 2.126085472, 1.719190419),
        10: (7.036755652, 4.963975011, 4.257900555),
    },
    "resnn_lyr20n40_leakyrelu": {
        0.1: (6345.413806, 1.951772812, 0.2840826814),
        1: (55511.69329, 726.128718, 4.32082025),
        10: (102346.7548, 1051.514759, 986.991171),
    },
}


def load(name):
    data = np.load(f"{NPZ_DIR}/{name}.npz", allow_pickle=True)
    n_layers = len([k for k in data.files if k.startswith("w")])
    weights = [data[f"w{i}"] for i in range(1, n_layers + 1)]
    biases = [data[f"b{i}"] for i in range(1, n_layers + 1)]
    return LipConstEstimator(weights=weights, biases=biases, A=data["A"],
                             B=data["B"], activation=str(data["activation"]))


print(f"{'network':26s} {'dz':>5s} {'algo':5s} {'Python':>14s} {'MATLAB':>14s} {'rel diff':>9s}")
for name, radii in REFERENCE.items():
    estimator = load(name)
    for dz, ref_values in radii.items():
        for algo, ref in zip(("CF", "Fast", "Acc"), ref_values):
            L, _, _ = estimator.estimate_resnn_local(center=CENTER, epsilon=dz, algo=algo)
            print(f"{name:26s} {dz:5g} {algo:5s} {L:14.6f} {ref:14.6f} {abs(L - ref) / ref:9.2e}")
