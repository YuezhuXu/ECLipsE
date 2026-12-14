# Scalable and Accurate Local Lipschitz Estimation of Residual Neural Networks

MATLAB and Python code for all experiments in the AAAI-27 paper
"Scalable and Accurate Local Lipschitz Estimation of Residual Neural
Networks" by Yuezhu Xu and S. Sivaranjani, including the appendix.
Running the steps below regenerates every network, result file, and figure.
No networks or results are stored in this folder.

## Requirements

- MATLAB R2023b
- CVX 2.2 with SDPT3 4.0 (Ours), SeDuMi 1.3.4 (ECLipsE-Gen-Local), and
  MOSEK 9.1.9 (LipSDP)
- YALMIP with MOSEK 10.1 (GLipSDP)
- Python 3 with `numpy`, `scipy`, `torch`, and `torchvision` (MNIST
  training and the LipLT check)

The solvers and modeling packages are not included. The reported
computation times were measured on a 13th Gen Intel Core i7-1360P with
16 GB of memory, running Windows 11, without GPU acceleration.

## Reproducing the results

Start MATLAB in this folder and run the steps in order. All MATLAB entry
points are plain scripts (press Run).

1. **Random ResNNs.** Run `generate_random_datasets.m`. It writes the two
   grids to `datasets/random_AId_elu/` (A = I, ELU, depths 2 to 30,
   widths 20 to 50) and `datasets/random_full_leakyrelu/` (dense A,
   leaky ReLU, depths 20 to 60, widths 40 to 100). The networks are
   generated with fixed random seeds.
2. **MNIST ResNN.** Run `python MNIST_ResNN/train_mnist_resnn.py`. It
   downloads MNIST to `datasets/MNIST/`, trains the ResNN with seed 0 until
   the test accuracy reaches 98%, and writes the network and the center
   (the first test image) to `datasets/mnist_resnn/`.
3. **Random-network experiments.** Run `run_random_experiments.m`. It runs
   Ours and ECLipsE-Gen-Local on both grids, LipSDP and GLipSDP on the
   identity-skip grid, and then the center Jacobian norms, LipLT, and the
   sampled lower bound on both grids. Results go to
   `results/random_AId_elu/` and `results/random_full_leakyrelu/`.
4. **MNIST experiments.** Run `run_MNIST_ResNN.m`. It runs all methods on
   the MNIST ResNN (results in `results/mnist_resnn/`) and stores the
   trivial bounds `Trivial_Lip.csv` of all networks.
5. **Isolating the terminal certificate.** Run
   `TerminalIsolation/terminal_isolation.m` and then
   `TerminalIsolation/cancellation_kappa.m`. Results go to
   `results/terminal_isolation/`.
6. **Figures.** Run `plotting/plot_AId.m` and `plotting/plot_full.m`. The
   panels are saved to `plotting/figures/`.
7. **LipLT check (optional).** Clone
   [crm-liplt](https://github.com/o4lc/crm-liplt) into `LipLT/crm-liplt/`
   and run `python LipLT/validate_against_crm_liplt.py`.

Each method folder also contains its own main scripts, which can be run on
their own once the datasets exist.

## Where each result comes from

All CSV matrices have one row per width and one column per depth.
`dz01`, `dz1`, and `dz10` denote the radii 0.1, 1, and 10 (`dz05` is 0.5).

| Paper | Script | Result files |
| --- | --- | --- |
| Figure 1, moderately sized identity-skip ResNNs | `plotting/plot_AId.m` | `results/random_AId_elu/` |
| Figure 2, large-scale full-skip ResNNs | `plotting/plot_full.m` | `results/random_full_leakyrelu/` |
| Results on the MNIST ResNN | `run_MNIST_ResNN.m` | `results/mnist_resnn/` |
| Appendix B.3, LipLT and sampled lower bound | `LipLT/`, `SampledJacobianLowerBound/` | `LipLT_*.csv`, `SampledJacobianLowerBound_*.csv` |
| Appendix B.3, LipLT check | `LipLT/validate_against_crm_liplt.py` | printed |
| Appendix B.5, Ours vs. EGL-match | `TerminalIsolation/terminal_isolation.m` | `terminal_isolation.csv`, `terminal_isolation_zero_margin.csv` |
| Appendix B.5, cancellation measure | `TerminalIsolation/cancellation_kappa.m` | `cancellation_*.csv` |
| Appendix C, complete data | scripts of steps 3 and 4 | all CSVs of the random grids and the MNIST ResNN |

The result files of each method are

| Method | Files |
| --- | --- |
| Ours (`Acc`, `Fast`, `CF`) | `Ours_<variant>_Lip_<dz>.csv`, `Ours_<variant>_time_<dz>.csv`, `Ours_<variant>_fallback_times_<dz>.csv` |
| ECLipsE-Gen-Local, branch-separated (EGL) | `ECLipsE_Gen_Local_Separate_<variant>_<Lip/time/fallback_times>_<dz>.csv` |
| LipSDP-neuron and LipSDP-layer, branch-separated | `LipSDP_Separate_<Lip/time>_<neuron/layer>.csv` |
| GLipSDP | `GLipSDP_Lip.csv`, `GLipSDP_time.csv` |
| LipLT | `LipLT_Lip.csv`, `LipLT_time.csv` |
| Sampled lower bound | `SampledJacobianLowerBound_<Lip/time>_<dz>.csv` |
| Center Jacobian norm | `Jacobnorm_norm.csv` |
| Trivial bound | `Trivial_Lip.csv` |

## Folder contents

- `Ours/`: the proposed estimator (`estimate_resnn_lipschitz.m`), its
  stage solvers in `ResNN_core/`, and the main scripts.
- `ECLipsE-Gen-Local_Separate/`: ECLipsE-Gen-Local applied to the nonlinear
  branch, giving ||A|| + ||B|| L_f. `ECLipsE_Gen_Local_matlab/` is based on
  commit `1b37d9b` of [ECLipsE](https://github.com/YuezhuXu/eclipse), with a
  fixed variable name, per-stage solver status output, and adjusted
  acceptance checks.
- `LipSDP/`: branch-separated LipSDP, using the MATLAB engine of
  [LipSDP](https://github.com/arobey1/LipSDP) (MIT license, see
  `LipSDP/LipSDP/LICENSE`).
- `GLipSDP/`: GLipSDP for identity-skip ResNNs, using the code of Pauli et
  al., "Lipschitz constant estimation for general neural network
  architectures using control tools".
- `LipLT/`: LipLT (Fazlyab et al., NeurIPS 2023) written for the residual
  form, and the check against the authors' code.
- `SampledJacobianLowerBound/`: sampled lower bound on the local Lipschitz
  constant.
- `TerminalIsolation/`: EGL-match and the cancellation measure.
- `MNIST_ResNN/`: training and export of the MNIST ResNN.
- `ResNN_random.m`, `generate_random_datasets.m`: random ResNN generation.
- `calculate_trivial_lipschitz_bounds.m`,
  `calculate_center_jacobian_norms.m`: reference values.
- `plotting/`: the figure scripts.
