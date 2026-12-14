function [Lip, time_used, info] = ECLipsE_ResNN_Global(weights, A, B, actv, algo)
%ECLIPSE_RESNN_GLOBAL Certified global l2 Lipschitz estimate of a residual
%   neural network g(z) = A*z + B*f(z), valid for all inputs. The global
%   slope bounds of the activation are used at every hidden layer.
%
%   weights : cell array with the weights of the feedforward branch f. The
%             last layer is affine. Biases do not affect the bound.
%   A, B    : skip matrix (dN-by-d0) and branch matrix (dN-by-dN).
%   actv    : 'relu', 'leakyrelu', 'elu', 'sigmoid', 'tanh', 'silu',
%             'swish', or 'softplus', used at every hidden layer.
%   algo    : 'Acc', 'Fast', or 'CF'. CF is not available for silu and
%             swish, whose derivative takes both signs, and returns the
%             smallest of the residual-aware closed-form bound, the
%             branch-separable closed-form bound, and the trivial bound
%             (see README.md).
%
%   Lip       : certified Lipschitz upper bound, NaN if the estimation fails.
%   time_used : computation time in seconds.
%   info      : status, selected terminal variant, and stage history.
%
%   The Acc and Fast variants require CVX with SDPT3.

root_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(root_dir, 'ResNN_core'));
addpath(fullfile(root_dir, 'utils'));

if ~iscell(weights) || isempty(weights) || ~ismatrix(weights{1})
    error('ResNNLip:InvalidWeights', ...
          'weights must be a nonempty cell array of real matrices.');
end
d0 = size(weights{1}, 2);
biases = cellfun(@(W) zeros(size(W, 1), 1), weights, 'UniformOutput', false);

time_start = tic;
[Lip, info] = resnn_estimate(weights, biases, A, B, zeros(d0, 1), 0, ...
    actv, algo, 'global', 'ECLipsE-ResNN-Global');
[Lip, info] = resnn_cf_tightest(Lip, info, weights, biases, A, B, ...
    zeros(d0, 1), 0, actv, 'global', 'ECLipsE-ResNN-Global');
time_used = toc(time_start);
end
