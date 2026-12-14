"""Check main_random_LipLT.m against the authors' unmodified class.

Runs crm-liplt's SequentialLipltLipschitz.calculateNetworkLipschitz() on the
branch f~ (weights W_1..W_{N-1}, B*W_N; H = 0) and compares
sigma_max(A) + that value with LipLT_Separate_Lip.csv written by
main_random_LipLT.m. Their class hard-codes the slope range [0, 1] (factor 0.5),
so the check uses the ELU grid, whose global slopes are exactly [0, 1].
Power iteration approaches each norm from below, so their value should be
equal to or slightly below ours.
Clone https://github.com/o4lc/crm-liplt into LipLT/crm-liplt, then run
  python validate_against_crm_liplt.py   (needs torch, scipy)
after main_random_LipLT.m.
"""
import os, sys
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

number_of_power_iterations = 1000
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

here = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(here)
sys.path.insert(0, os.path.join(here, 'crm-liplt'))
from Networks.NetworkModels import SequentialLipltLipschitz

grid, activation = 'random_AId_elu', 'elu'
layers_list, neurons_list = [2, 5, 10, 20, 30], [20, 30, 40, 50]
ours = np.loadtxt(os.path.join(project_dir, 'results', grid, 'LipLT_Separate_Lip.csv'),
                  delimiter=',', ndmin=2)

relative_differences = []
for j, depth in enumerate(layers_list):
    for i, width in enumerate(neurons_list):
        name = f'lyr{depth:02d}n{width:02d}_{activation}.mat'
        data = sio.loadmat(os.path.join(project_dir, 'datasets', grid, name))
        weights = list(data['weights'].ravel())
        weights[-1] = data['B'] @ weights[-1]
        layers = []
        for k, W in enumerate(weights):
            linear = nn.Linear(W.shape[1], W.shape[0], bias=False)
            linear.weight.data = torch.tensor(W)
            layers.append(linear)
            if k < len(weights) - 1:
                layers.append(nn.ReLU())      # only the slope range [0, 1] is used
        net = SequentialLipltLipschitz(layers, (weights[0].shape[1],), torch.device('cpu'),
                                       perClassLipschitz=False,
                                       numberOfPowerIterations=number_of_power_iterations,
                                       weightInitialization='standard',
                                       pairwiseLipschitz=False)
        with torch.no_grad():
            theirs = float(net.calculateNetworkLipschitz()) + np.linalg.norm(data['A'], 2)
        relative_differences.append(theirs / ours[i, j] - 1)
        print(f'{name} | theirs {theirs:.10g} | ours {ours[i, j]:.10g} | '
              f'relative difference {relative_differences[-1]:.2e}')

print(f'max |relative difference| = {np.max(np.abs(relative_differences)):.2e}')
