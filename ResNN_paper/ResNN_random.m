function ResNN_random(lyr_list, n_list, activation, identity_A, zc)
%RESNN_RANDOM Generate the ELU or leaky-ReLU random ResNN datasets.
%   The residual and neural branches are scaled so their center-Jacobian
%   norm ratio lies in [0.2, 5].

root_dir = fileparts(mfilename('fullpath'));
d0 = 5;
if nargin < 4, identity_A = false; end
if nargin < 5 || isempty(zc), zc = zeros(d0, 1); end
zc = zc(:);
if ~islogical(identity_A) || ~isscalar(identity_A)
    error('ResNN_random:InvalidIdentityA', 'identity_A must be logical.');
end
if numel(zc) ~= d0 || any(~isfinite(zc))
    error('ResNN_random:InvalidInputCenter', ...
          'zc must contain five finite entries.');
end

activation = normalize_activation_name(activation);
activation_slope_bound = global_slope_bound(activation);
if identity_A
    dN = d0;
    dataset_subfolder = sprintf('random_AId_%s', activation);
else
    dN = 2;
    dataset_subfolder = sprintf('random_full_%s', activation);
end
dataset_dir = fullfile(root_dir, 'datasets', dataset_subfolder);
if ~exist(dataset_dir, 'dir'), mkdir(dataset_dir); end

min_center_branch_ratio = 0.2;
max_center_branch_ratio = 5;
bias_mean = 2;
bias_std = 1;
hidden_weight_gain = 1.1;
A_scale = 1;
max_generation_attempts = 100;

for lyr = lyr_list
    for n = n_list
        architecture_pair_id = (lyr + n) * (lyr + n + 1) / 2 + n;
        random_seed = mod(architecture_pair_id+3388, 2^32);
        rng(random_seed, 'twister');
        target_center_branch_ratio = exp( ...
            log(min_center_branch_ratio) + rand * ...
            (log(max_center_branch_ratio) - ...
             log(min_center_branch_ratio)));
        generation_ok = false;

        for generation_attempt = 1:max_generation_attempts
            weights = cell(lyr, 1);
            biases = cell(lyr, 1);
            weights{1} = hidden_weight_gain * randn(n, d0) / sqrt(d0);
            biases{1} = bias_mean + bias_std * randn(n, 1);
            for i = 2:(lyr - 1)
                weights{i} = hidden_weight_gain * randn(n, n) / sqrt(n);
                biases{i} = bias_mean + bias_std * randn(n, 1);
            end
            weights{lyr} = randn(dN, n) / sqrt(n);
            biases{lyr} = bias_std * randn(dN, 1);

            if identity_A
                A0 = eye(d0);
            else
                A0 = A_scale * randn(dN, d0) / sqrt(d0);
            end
            B0 = randn(dN, dN) / sqrt(dN);
            Jnn_center = center_jacobian( ...
                weights, biases, zc, activation);
            weight_spectral_norms = cellfun(@(W) norm(W, 2), weights);
            branch_trivial_lipschitz_bound = exp( ...
                (lyr - 1) * log(activation_slope_bound) + ...
                sum(log(weight_spectral_norms)));
            A0_norm = norm(A0, 2);
            BJ0_center_norm = norm(B0 * Jnn_center, 2);
            generation_ok = all(isfinite(Jnn_center(:))) && ...
                isfinite(BJ0_center_norm) && BJ0_center_norm > 0 && ...
                isfinite(branch_trivial_lipschitz_bound) && ...
                branch_trivial_lipschitz_bound > 0;
            if generation_ok, break; end
        end
        if ~generation_ok
            error('ResNN_random:CenterJacobianCollapsed', ...
                  'Failed to generate a finite nonzero center Jacobian.');
        end

        if identity_A
            A = A0;
            B = target_center_branch_ratio * ...
                A0_norm / BJ0_center_norm * B0;
        else
            A_balance_scale = sqrt( ...
                BJ0_center_norm / ...
                (target_center_branch_ratio * A0_norm));
            B_balance_scale = 1 / A_balance_scale;
            A = A_balance_scale * A0;
            B = B_balance_scale * B0;
        end

        A_spectral_norm = norm(A, 2);
        B_spectral_norm = norm(B, 2);
        BJ_center = B * Jnn_center;
        Jnn_center_norm = norm(Jnn_center, 2);
        BJ_center_norm = norm(BJ_center, 2);
        center_branch_ratio = BJ_center_norm / A_spectral_norm;
        trivial_lipschitz_bound = A_spectral_norm + ...
            B_spectral_norm * branch_trivial_lipschitz_bound;
        if center_branch_ratio < ...
                (1 - 1e-10) * min_center_branch_ratio || ...
                center_branch_ratio > ...
                (1 + 1e-10) * max_center_branch_ratio
            error('ResNN_random:CenterBranchImbalance', ...
                  'The two center branches are not balanced.');
        end
        generator_version = 'gaussian_center_balanced_v8';

        filename = sprintf('lyr%02dn%02d_%s.mat', lyr, n, activation);
        save(fullfile(dataset_dir, filename), ...
             'weights', 'biases', 'A', 'B', 'activation', ...
             'd0', 'dN', 'lyr', 'n', 'random_seed', ...
             'architecture_pair_id', 'generator_version', ...
             'activation_slope_bound', ...
             'branch_trivial_lipschitz_bound', ...
             'trivial_lipschitz_bound', 'A_spectral_norm', ...
             'B_spectral_norm', 'weight_spectral_norms', ...
             'bias_mean', 'bias_std', 'hidden_weight_gain', 'A_scale', ...
             'zc', 'Jnn_center', ...
             'BJ_center', 'Jnn_center_norm', 'BJ_center_norm', ...
             'center_branch_ratio', 'target_center_branch_ratio', ...
             'min_center_branch_ratio', 'max_center_branch_ratio', ...
             'generation_attempt', ...
             'max_generation_attempts', 'identity_A');
        fprintf(['Saved %s | seed=%u | attempt=%d | L_triv=%g | ' ...
                 '||A||=%g | ||BJ(zc)||=%g | center ratio=%g\n'], ...
                filename, random_seed, generation_attempt, ...
                trivial_lipschitz_bound, A_spectral_norm, ...
                BJ_center_norm, center_branch_ratio);
    end
end
end

function name = normalize_activation_name(activation)
%NORMALIZE_ACTIVATION_NAME Validate the two experiment activations.
name = lower(strtrim(char(activation)));
name = strrep(strrep(name, '-', '_'), ' ', '_');
valid = {'leakyrelu', 'elu'};
if ~any(strcmp(name, valid))
    error('ResNN_random:UnsupportedActivation', ...
          'Only ELU and leaky-ReLU are supported: %s.', name);
end
end

function bound = global_slope_bound(~)
%GLOBAL_SLOPE_BOUND Return the global slope bound for the two activations.
bound = 1;
end

function Jnn = center_jacobian(weights, biases, z, activation)
%CENTER_JACOBIAN Evaluate the neural branch Jacobian at one input.
nh = numel(weights) - 1;
J = eye(numel(z));
for i = 1:nh
    v = weights{i} * z + biases{i};
    s = activation_derivative(v, activation);
    J = bsxfun(@times, s, weights{i} * J);
    z = apply_activation(v, activation);
end
Jnn = weights{end} * J;
end

function y = apply_activation(x, activation)
%APPLY_ACTIVATION Evaluate ELU or leaky-ReLU elementwise.
switch activation
    case 'leakyrelu', y = max(x, 0.01 * x);
    case 'elu'
        y = x; q = x < 0; y(q) = exp(x(q)) - 1;
end
end

function s = activation_derivative(x, activation)
%ACTIVATION_DERIVATIVE Evaluate ELU or leaky-ReLU derivatives.
switch activation
    case 'leakyrelu'
        s = ones(size(x)); s(x < 0) = 0.01;
    case 'elu'
        s = ones(size(x)); q = x < 0; s(q) = exp(x(q));
end
end
