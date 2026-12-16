# Compute Certified Lipschitz Bounds for Neural Networks

Need a certified Lipschitz bound for a neural network? You may want to measure how sensitive its outputs are to input changes, analyze adversarial robustness near a particular input, or bound the behavior of neural-network controllers in learning-enabled systems.

Start by choosing **where the bound should hold** and **how much computation you can afford**. ECLipsE provides global and local Lipschitz constant estimation for fully connected feedforward neural networks (FNNs) and residual neural networks (ResNNs), with maintained Python and MATLAB implementations.

**[Global or local?](#1-do-you-need-a-global-or-local-bound) · [Choose an algorithm](#2-choose-an-algorithm) · [Performance and runtime](#3-performance-and-runtime) · [Quick start](#4-run-your-first-bound-in-python) · [MATLAB](#5-use-matlab) · [How it works](#6-what-does-eclipse-actually-do) · [Papers and reproduction](#papers-and-citations)**

[![PyPI](https://img.shields.io/pypi/v/eclipse-nn.svg)](https://pypi.org/project/eclipse-nn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 1. Do you need a global or local bound?

A neural network Lipschitz bound limits how much the output can change when the input changes. For a network $f$, either an FNN or a ResNN, an upper bound $L$ satisfies

$$
\lVert f(x)-f(y)\rVert_2 \leq L\lVert x-y\rVert_2
$$

for all input pairs in the region being analyzed. A smaller valid bound gives a tighter limit on output variation. The goal is to compute an upper bound on the Lipschitz constant; it need not equal the smallest possible constant.

| Your question | Choose | What the bound covers |
| --- | --- | --- |
| How sensitive can this network be across its full admissible domain? | **Global** | One bound over the full admissible domain |
| How sensitive is this network near an input or operating point? | **Local** | A specified region around a center $x_0$ |

A **global Lipschitz constant** bound is useful when you need a single sensitivity bound without choosing an input center or perturbation radius.

A **local Lipschitz constant** bound applies to a region such as $\lVert x-x_0\rVert\leq\epsilon$. It can be substantially tighter because the method uses activation-slope information specific to that region. For example, a ReLU neuron may remain entirely active or inactive near $x_0$, even though both behaviors are possible globally.

These bounds can support sensitivity analysis, neural network verification, reachability analysis, and robustness certification. For certified robustness of a classifier, the Lipschitz bound must be combined with an appropriate output-margin condition.

## 2. Choose an algorithm

Choose the network type and the global or local family first, then balance runtime against certificate tightness.

| Algorithm | Scope | Practical role | Computation |
| --- | --- | --- | --- |
| **ECLipsE-Fast+ / ECLipsE-Fast** / **ECLipsE-ResNN-Global-CF** | Global | Very fast first bound | Closed-form layerwise computation |
| **ECLipsE** / **ECLipsE-ResNN-Global-Fast** / **ECLipsE-ResNN-Global-Acc** | Global | Tighter-bound option when more time is available | Layerwise semidefinite programming (SDP) |
| **ECLipsE-Gen-Local-CF** / **ECLipsE-ResNN-Local-CF** | Local | Very fast option for a limited time budget | Closed-form layerwise computation |
| **ECLipsE-Gen-Local-Fast** / **ECLipsE-ResNN-Local-Fast** | Local | Balanced starting point | Reduced layerwise optimization |
| **ECLipsE-Gen-Local-Acc** / **ECLipsE-ResNN-Local-Acc** | Local | Tightest-bound option in the local family | More flexible layerwise optimization |

The current Python interface exposes the fast global method as `estimate("ECLipsE_Fast")`; it does not expose a separate `"ECLipsE_Fast+"` option.

The ECLipsE-ResNN variants extend these methods to ResNNs. ECLipsE-ResNN-Global has the same CF, Fast, and Acc variants as the local family, with the global slope bounds of the activation.

For local analysis of both FNNs and ResNNs, the practical progression is:

```mermaid
flowchart LR
    CF("CF<br/>Fastest") --> Fast("Fast<br/>Balanced — start here")
    Fast --> Acc("Acc<br/>Tightest")

    style CF fill:#E8F4FD,stroke:#2878A8,stroke-width:2px,color:#163A50
    style Fast fill:#DDF3EE,stroke:#147D6A,stroke-width:3px,color:#12483E
    style Acc fill:#FFF1D6,stroke:#B7791F,stroke-width:2px,color:#654515
    linkStyle default stroke:#64748B,stroke-width:2px
```

**Unsure where to start? Try local Fast first.**

- If it is too slow for your budget, switch to **CF**.
- If its runtime is acceptable, continue with **Fast**.
- If it finishes comfortably within your budget and a tighter bound would help, try **Acc**.

This progression describes the intended tradeoff. Actual bound tightness and runtime depend on the network, input region, and numerical solver behavior.

The closed-form methods require compatible activation-slope bounds: the lower and upper slopes must have the same sign, allowing zero. ReLU satisfies this condition. If CF rejects the slope bounds, use Fast or Acc.

## 3. Performance and runtime

### Global bound quality and runtime

The following plots compare global Lipschitz estimates and computation times in the reported experiments. Smaller valid bounds give tighter sensitivity certificates; lower runtimes reduce the computational cost.

<p align="center">
  <img src="assets/readme/eclipse_estimates.png" width="48%" alt="Comparison of global Lipschitz upper bounds">
  <img src="assets/readme/eclipse_time.png" width="48%" alt="Comparison of global Lipschitz estimation runtimes">
</p>

### Local bound quality as the region becomes local

The following plot shows how local Lipschitz estimates change as the input radius decreases. Smaller regions can provide more precise activation-slope information, allowing substantially tighter certificates.

<p align="center">
  <img src="assets/readme/gen_local_radius.svg" width="620" alt="Local Lipschitz estimates as the input region radius decreases">
</p>

### Representative runtimes

The following examples give a rough sense of scale:

| Network | ECLipsE-Fast | Gen-Local-CF | Gen-Local-Fast | Gen-Local-Acc |
| --- | --- | --- | --- | --- |
| 30 layers × 60 neurons | <1 s | <1 s | 34 s | 127 s |
| 60 layers × 100 neurons | <1 s | 2.0 s | 277 s | 1109 s |
| 70 layers × 120 neurons | <1 s | 3.4 s | 352 s | 1431 s |

These benchmarks were run on a **Windows laptop with a 12-core CPU and 16 GB RAM**, with **no specialized HPC hardware**.

They are representative runtimes, not guarantees. Layer widths, activation functions, local regions, solver settings, and implementation details all affect computation time. The experiments used relatively modest laptop hardware; faster CPUs, workstations, or server hardware may yield substantially shorter runtimes.

### Estimate runtime on your own machine

ECLipsE processes the network **compositionally, layer by layer**. For networks with roughly comparable layer widths, runtime scales approximately linearly with the number of layers.

After observing the first several certification stages, estimate the total runtime as

$$
T_{\mathrm{total}} \approx \frac{t_k}{k}N,
$$

where $k$ completed stages took $t_k$ seconds and the network contains $N$ certification stages.

For example, if the first 5 layers of a 50-layer network take 20 seconds, a rough estimate is

$$
T_{\mathrm{total}} \approx \frac{20}{5}\times 50 = 200\ \text{seconds}.
$$

Use consistent stage counts when applying this estimate: activation stages and the final output calculation may be counted separately by the implementation.

A practical workflow is:

1. Start local analysis with **Fast**.
2. Watch the layer progress messages and measure elapsed time over several completed stages.
3. Estimate total runtime on your own hardware.
4. Compare the estimate with your computational budget.
5. Restart with **CF** if Fast is too expensive, or continue with **Fast** if the estimate is acceptable.
6. Try **Acc** afterward if substantial budget remains and a tighter certificate is useful.

The Python implementation prints layer progress but does not return intermediate timestamps; use elapsed wall-clock time alongside those messages. The estimate becomes less reliable when later layers are much wider or optimization difficulty varies substantially across stages.

You do not have to rely only on benchmark times from our machine—the layerwise structure lets you assess the cost on yours.

## 4. Run your first bound in Python

The Python package supports both fully connected feedforward networks (FNNs) and residual networks (ResNNs) of the form $g(z)=Az+Bf(z)$.

### Install the package

```bash
pip install eclipse-nn
```

For development from source:

```bash
git clone https://github.com/YuezhuXu/ECLipsE.git
cd ECLipsE
pip install -r requirements.txt
```

The package uses PyTorch, NumPy, SciPy, and CVXPY. The FNN SDP routine uses SCS. ResNN SDP variants prefer CLARABEL when installed and fall back to SCS.

### Step 1: Define or load a PyTorch model

Start with a fully connected feedforward ReLU network:

```python
import torch
import torch.nn as nn
from eclipse_nn import LipConstEstimator

model = nn.Sequential(
    nn.Linear(5, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
).double().eval()
```

This example has five inputs, two hidden layers, and two outputs. Its randomly initialized weights are sufficient to demonstrate the API. For your application, load your trained weights before creating the estimator.

Use a supported fully connected architecture. The model extractor is not a general converter for arbitrary PyTorch computation graphs.

### Step 2: Create the estimator

```python
estimator = LipConstEstimator(model=model)
```

The estimator extracts the network weights, biases, and activation information. Recreate it if you subsequently change the model weights.

### Step 3: Compute a fast global bound

```python
L_fast = estimator.estimate("ECLipsE_Fast")
print("Fast global bound:", L_fast)
```

This is a useful first check when you want a global bound with little computation. You do not need to specify a center or an input radius.

### Step 4: Try a tighter global bound

```python
L_eclipse = estimator.estimate("ECLipsE")
print("Optimization-based global bound:", L_eclipse)
```

ECLipsE uses layerwise optimization to seek a tighter certificate. Compare the resulting bound and runtime with the fast method to decide whether the additional computation is useful for your application.

### Step 5: Define the local region

For local analysis, choose an input center and perturbation size:

```python
center = torch.zeros(5, dtype=torch.float64)
epsilon = 0.1
```

The center must match the network's input dimension.

In the current Python implementation, `epsilon` is treated as a coordinatewise perturbation radius: the box $\lVert x-x_0\rVert_\infty\leq\epsilon$ is enclosed using the Euclidean radius $\sqrt{d}\epsilon$, where $d$ is the input dimension. The returned Lipschitz bound uses Euclidean input and output norms.

Choose the center and radius in the same input coordinates used by your model, including any preprocessing.

### Step 6: Start with local Fast

```python
from time import perf_counter

start = perf_counter()

L_local = estimator.estimate_gen_local(
    center=center,
    epsilon=epsilon,
    actv="relu",
    algo="Fast",
)

elapsed = perf_counter() - start

print("Local Fast bound:", L_local)
print(f"Elapsed time: {elapsed:.1f} s")
```

`actv="relu"` matches the hidden activations in this example. The local method propagates information about the specified region to refine the activation slopes at each layer.

The current Python implementation returns the bound directly. The external timer measures the full call.

### Step 7: Change the algorithm to fit your budget

For a faster local calculation, change only `algo` to `"CF"`:

```python
L_cf = estimator.estimate_gen_local(
    center=center,
    epsilon=epsilon,
    actv="relu",
    algo="CF",
)
print("Local CF bound:", L_cf)
```

If you have more time and want to seek a tighter bound, use `"Acc"`:

```python
L_acc = estimator.estimate_gen_local(
    center=center,
    epsilon=epsilon,
    actv="relu",
    algo="Acc",
)
print("Local Acc bound:", L_acc)
```

Keep the model, center, and epsilon fixed when comparing algorithms. Smaller valid bounds provide tighter sensitivity certificates for the same region.

Additional examples are available under [`demo/`](demo/).

### Estimate a residual-network bound

The residual estimator covers $g(z)=Az+Bf(z)$, where `weights` and `biases` describe the feedforward branch and its final layer is affine. The branch uses the same supported activation between each pair of linear layers. `A` has shape `(branch_output, input)` and `B` has shape `(branch_output, branch_output)`.

Pass the branch matrices directly:

```python
import numpy as np
from eclipse_nn import LipConstEstimator

estimator = LipConstEstimator(
    weights=weights,
    biases=biases,
    A=A,
    B=B,
    activation="relu",
)

L_global, global_time, global_info = estimator.estimate_resnn_global(algo="Fast")
L_local, local_time, local_info = estimator.estimate_resnn_local(
    center=np.zeros(A.shape[1]),
    epsilon=0.1,  # Euclidean-ball radius
    algo="CF",
)
```

Both methods return `(bound, elapsed_seconds, info)`. Supported variants are `"CF"`, `"Fast"`, and `"Acc"`; `"CF"` is closed-form, while the other variants use CVXPY semidefinite programs with certified fallback behavior. Local ResNN `epsilon` is the Euclidean radius (unlike the coordinatewise convention documented for the existing FNN `estimate_gen_local` API).

Alternatively, `LipConstEstimator(model=model)` extracts ResNNs that expose `branch`, `A`, and `B` attributes, with the branch represented by `Linear` layers separated by one shared supported activation. See [`demo/demo_resnn.py`](demo/demo_resnn.py), which loads the MATLAB-derived sample at [`demo/sampleweights/npz/resnn_lyr02n20_elu.npz`](demo/sampleweights/npz/resnn_lyr02n20_elu.npz).

The implementation keeps the FNN estimator unchanged and organizes residual certificate logic under `src/eclipse_nn/resnn_core/`: activation slope bounds, numerical helpers, closed-form multipliers, hidden-stage solvers, terminal-stage solvers, and the estimator class are separate modules. `LipConstEstimator` owns model/data dispatch, while `extract_model_info.py` preserves FNN extraction and adds a dedicated ResNN extractor. `eclipse_nn.resnn` remains a compatibility re-export.

## 5. Use MATLAB

Maintained MATLAB implementations are available under [`Matlab_implementation/`](Matlab_implementation/). Run the following from the repository root.

For global analysis, provide the network's weight matrices as a cell array:

```matlab
addpath(fullfile('Matlab_implementation', 'ECLipsE'));

[L_fast, time_fast, trivial_bound] = ECLipsE_Fast(weights);
[L, time_used, trivial_bound] = ECLipsE(weights);
```

For local analysis, also provide the bias vectors, activation, center, and radius:

```matlab
addpath(fullfile('Matlab_implementation', 'ECLipsE_Gen_Local'));
addpath(fullfile('Matlab_implementation', 'ECLipsE_Gen_Local', 'utils'));

[L, alphas, betas, time_used, status] = ECLipsE_Gen_Local( ...
    weights, biases, 'relu', center, epsilon, 'Fast');
```

Change `'Fast'` to `'CF'` or `'Acc'` to use the other local variants. The SDP-based MATLAB variants require [CVX](https://cvxr.com/cvx/).

For a residual neural network $g(z) = Az + Bf(z)$ with a feedforward branch $f$, also provide the skip matrix `A` and the branch matrix `B`:

```matlab
addpath(fullfile('Matlab_implementation', 'ECLipsE_ResNN'));

[L, alphas, betas, time_used, info] = ECLipsE_ResNN_Local( ...
    weights, biases, A, B, 'relu', center, epsilon, 'Fast');
[L_global, time_global, info_global] = ECLipsE_ResNN_Global( ...
    weights, A, B, 'relu', 'Fast');
```

Both functions accept `'Acc'`, `'Fast'`, or `'CF'`. The global version uses the global slope bounds of the activation at every hidden layer. The `'Acc'` and `'Fast'` variants require CVX with SDPT3.

`weights` and `biases` describe the branch $f$ in the same way as for an FNN. `A` is $d_N \times d_0$ and `B` is $d_N \times d_N$, where $d_0$ is the input dimension and $d_N$ is the output dimension of $f$. A runnable example on a small random ResNN is in [`demo/demo_ECLipsE_ResNN.m`](demo/demo_ECLipsE_ResNN.m).

## 6. What does ECLipsE actually do?

Many optimization-based approaches to Lipschitz constant estimation formulate a large network-level problem. As the network grows deeper, solving that problem can become expensive.

ECLipsE exploits the cascade structure of feedforward networks. It processes the network layer by layer and composes the resulting certificates, replacing a large network-level calculation with smaller stagewise calculations. This enables scalability with network depth, with approximately linear depth dependence when layer widths and stage costs are comparable.

For a ResNN, the skip connection bypasses the cascade. ECLipsE-ResNN processes the feedforward branch layer by layer in the same way and accounts for the skip connection with a residual-aware certificate at the final stage.

The variants differ in how much optimization they perform at each stage:

- **Global ECLipsE** uses semidefinite programming; **ECLipsE-Fast** uses closed-form calculations.
- **Local ECLipsE** additionally propagates region information and refines neuronwise activation slopes.
- **Local CF, Fast, and Acc** trade computational cost against the flexibility of the stagewise certificate.
- **ECLipsE-ResNN-Global** and **ECLipsE-ResNN-Local** extend the global and local variants to residual networks, each with CF, Fast, and Acc.

Local information matters because a neuron may explore only a small part of its activation function over the input region. Restricting its slope range can substantially tighten the resulting bound.

The maintained implementations include numerical feasibility checks and fallback handling where applicable. Inspect diagnostic messages when optimization encounters difficulties.

## Papers and citations

For new applications, use the maintained Python package or [`Matlab_implementation/`](Matlab_implementation/). The paper directories below are preserved for reproducing published experiments.

### Global Lipschitz estimation

Yuezhu Xu and S. Sivaranjani, **“ECLipsE: Efficient Compositional Lipschitz Constant Estimation for Deep Neural Networks,”** NeurIPS 2024. [Read the paper](https://openreview.net/forum?id=61YYSy078Z).

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{
xu2024eclipse,
title={ECLipsE: Efficient Compositional Lipschitz Constant Estimation for Deep Neural Networks},
author={Yuezhu Xu and S Sivaranjani},
booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
year={2024},
url={https://openreview.net/forum?id=61YYSy078Z}
}
```

</details>

### Local Lipschitz estimation

Yuezhu Xu and S. Sivaranjani, **“ECLipsE-Gen-Local: Efficient Compositional Local Lipschitz Estimates for Deep Neural Networks,”** Transactions on Machine Learning Research, 2026. [Read the paper](https://openreview.net/forum?id=CuqnFjeu5a).

<details>
<summary>BibTeX</summary>

```bibtex
@article{
xu2026eclipsegenlocal,
title={ECLipsE-Gen-Local: Efficient Compositional Local Lipschitz Estimates for Deep Neural Networks},
author={Yuezhu Xu and S Sivaranjani},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=CuqnFjeu5a}
}
```

</details>

### Local Lipschitz estimation of residual networks

Yuezhu Xu and S. Sivaranjani, **“Scalable and Accurate Local Lipschitz Estimation of Residual Neural Networks,”** AAAI 2027.

## Reproducing the papers

The paper directories preserve the corresponding experimental implementations and code for generating their datasets and trained models. Generated data are stored locally under each paper's `datasets/` directory and are not tracked by Git.

These workflows are separate from installing and using the maintained package. Training and full data generation are unnecessary for the quick start above.

### ECLipsE — NeurIPS 2024

The original implementation and data-generation code are under [`ECLipsE_paper/`](ECLipsE_paper/).

From the repository root, generate the random networks:

```bash
cd ECLipsE_paper
python generate_random_weights.py
```

From that directory, train the MNIST models:

```bash
python training_MNIST.py
```

Alternatively, generate all required paper data:

```bash
python generate_all_data.py --all
```

Generated files are placed under:

```text
ECLipsE_paper/datasets/
```

The MATLAB paper experiments can then be reproduced using:

```text
ECLipsE_paper/Lip_estimates.m
```

### ECLipsE-Gen-Local — TMLR 2026

The implementation is under [`ECLipsE_Gen_Local_paper/`](ECLipsE_Gen_Local_paper/), with data-generation utilities in [`ECLipsE_Gen_Local_paper/data_generation/`](ECLipsE_Gen_Local_paper/data_generation/).

Starting again from the repository root, generate the random-network configurations:

```bash
cd ECLipsE_Gen_Local_paper/data_generation
python generate_random_ECLipsE_Gen_Local.py
```

From that directory, train the baseline and Jacobian-regularized MNIST models:

```bash
python training_mnist_jacreg.py
```

Generate the PGD robustness data:

```bash
python MNIST_attack.py
```

Alternatively, generate all required paper data:

```bash
python generate_all_data.py --all
```

Generated files are placed under:

```text
ECLipsE_Gen_Local_paper/datasets/
```

### Residual neural networks — AAAI 2027

The implementation and the code for generating the random and MNIST residual networks are under [`ResNN_paper/`](ResNN_paper/). Its [README](ResNN_paper/README.md) lists the requirements and the steps for reproducing every result and figure, including the appendix.

Generated files are placed under:

```text
ResNN_paper/datasets/
```

## License

ECLipsE is distributed under the [MIT License](LICENSE).
