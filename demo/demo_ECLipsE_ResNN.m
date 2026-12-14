% Certified local and global Lipschitz bounds of a small random residual
% neural network (ResNN) g(z) = A*z + B*f(z), where f is a feedforward
% branch with ReLU activations. The Fast and Acc variants require CVX with
% SDPT3.

clear; clc;

repo_root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(repo_root, 'Matlab_implementation', 'ECLipsE_ResNN'));

rng(0);

% Feedforward branch f: 5 -> 32 -> 32 -> 4
layer_sizes = [5, 32, 32, 4];
num_layers = numel(layer_sizes) - 1;
weights = cell(1, num_layers);
biases = cell(1, num_layers);
for i = 1:num_layers
    weights{i} = randn(layer_sizes(i+1), layer_sizes(i)) / sqrt(layer_sizes(i));
    biases{i} = 0.1 * randn(layer_sizes(i+1), 1);
end

% Skip matrix A (4-by-5) and branch matrix B (4-by-4)
A = randn(4, 5) / sqrt(5);
B = randn(4, 4) / sqrt(4);

% Local region ||z - center||_2 <= epsilon
center = randn(5, 1);
epsilon = 0.1;

algos = {'CF', 'Fast', 'Acc'};
L_local = zeros(1, numel(algos));
L_global = zeros(1, numel(algos));
time_local = zeros(1, numel(algos));
time_global = zeros(1, numel(algos));
for k = 1:numel(algos)
    [L_local(k), ~, ~, time_local(k)] = ECLipsE_ResNN_Local( ...
        weights, biases, A, B, 'relu', center, epsilon, algos{k});
    [L_global(k), time_global(k)] = ECLipsE_ResNN_Global( ...
        weights, A, B, 'relu', algos{k});
end

% Trivial bound ||A|| + ||B|| * prod_i ||W_i|| for comparison
L_trivial = norm(A) + norm(B) * prod(cellfun(@norm, weights));

fprintf('\n%-6s %16s %10s %16s %10s\n', 'Algo', 'Local bound', 'Time (s)', ...
    'Global bound', 'Time (s)');
for k = 1:numel(algos)
    fprintf('%-6s %16.4f %10.2f %16.4f %10.2f\n', algos{k}, L_local(k), ...
        time_local(k), L_global(k), time_global(k));
end
fprintf('Trivial bound: %.4f\n', L_trivial);
