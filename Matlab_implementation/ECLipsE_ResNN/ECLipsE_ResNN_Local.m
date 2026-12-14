function [Lip, alphas, betas, time_used, info] = ECLipsE_ResNN_Local( ...
    weights, biases, A, B, actv, centr, epsilon, algo)
%ECLIPSE_RESNN_LOCAL Certified local l2 Lipschitz estimate of a residual
%   neural network g(z) = A*z + B*f(z) over the ball ||z - centr||_2 <= epsilon.
%
%   weights, biases : cell arrays with the weights and biases of the
%                     feedforward branch f. The last layer is affine.
%   A, B            : skip matrix (dN-by-d0) and branch matrix (dN-by-dN).
%   actv            : 'relu', 'leakyrelu', 'elu', 'sigmoid', 'tanh', 'silu',
%                     'swish', or 'softplus', used at every hidden layer.
%   centr, epsilon  : center and radius of the input ball.
%   algo            : 'Acc', 'Fast', or 'CF'. CF requires
%                     alpha_j*beta_j >= 0 for every neuron, and returns the
%                     smallest of the residual-aware closed-form bound, the
%                     branch-separable closed-form bound, and the trivial
%                     bound (see README.md).
%
%   Lip             : certified Lipschitz upper bound, NaN if the
%                     estimation fails.
%   alphas, betas   : refined slope bounds of each hidden layer.
%   time_used       : computation time in seconds.
%   info            : status, selected terminal variant, and stage history.
%
%   The Acc and Fast variants require CVX with SDPT3.

root_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(root_dir, 'ResNN_core'));
addpath(fullfile(root_dir, 'utils'));

time_start = tic;
[Lip, info] = resnn_estimate(weights, biases, A, B, centr, epsilon, ...
    actv, algo, 'local', 'ECLipsE-ResNN-Local');
[Lip, info] = resnn_cf_tightest(Lip, info, weights, biases, A, B, ...
    centr, epsilon, actv, 'local', 'ECLipsE-ResNN-Local');
time_used = toc(time_start);

num_stages = numel(info.stage_history);
alphas = cell(1, num_stages);
betas = cell(1, num_stages);
for i = 1:num_stages
    if ~isempty(info.stage_history{i})
        alphas{i} = info.stage_history{i}.alpha_original;
        betas{i} = info.stage_history{i}.beta_original;
    end
end
end
