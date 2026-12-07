%% cancellation_kappa.m
% Relation between the skip-branch cancellation measure kappa and the gain
% of the residual-aware terminal certificate over EGL-match (Appendix B.5).
% Plain script: press Run (after terminal_isolation.m).
%
% For each large-scale full-skip ResNN,
%   kappa = ||A + B J_f(z_c)||_2 / (||A||_2 + ||B J_f(z_c)||_2),
% where J_f(z_c) is the Jacobian of the nonlinear branch at the center.
% The gain is L_EGL_match / L_Ours from terminal_isolation.csv.
%
% Output (results/terminal_isolation/):
%   cancellation_kappa.csv     one row per network: depth, width, kappa
%   cancellation_gain.csv      one row per (network, variant, deltaz):
%                              kappa, gain
%   cancellation_relation.csv  one row per (variant, deltaz): number of
%                              networks, Spearman rank correlation between
%                              kappa and gain, median gain for the 10
%                              smallest and the 10 largest kappa
% A negative Spearman correlation means that a smaller kappa (more
% cancellation) goes with a larger gain.

clear;
clc;

%% Settings

zc = [-8.8 12.7 -1.1 20.3 5.4]';
lyr_list = [20, 30, 40, 50, 60];
n_list = [40, 60, 80, 100];
actv_name = 'leakyrelu';
subfolder = 'random_full_leakyrelu';

%% Directories

here = fileparts(mfilename('fullpath'));
if isempty(here)
    here = pwd;
end
sim_root = fileparts(here);
addpath(fullfile(sim_root, 'Ours', 'utils'));
addpath(fullfile(sim_root, 'Ours', 'ResNN_core'));
dataset_dir = fullfile(sim_root, 'datasets', subfolder);
results_dir = fullfile(sim_root, 'results', 'terminal_isolation');
isolation_file = fullfile(results_dir, 'terminal_isolation.csv');
if ~isfile(isolation_file)
    error('Missing %s. Run terminal_isolation.m first.', isolation_file);
end

%% Kappa for every network

num_networks = numel(lyr_list) * numel(n_list);
kappa_depth = zeros(num_networks, 1);
kappa_width = zeros(num_networks, 1);
kappa_value = zeros(num_networks, 1);

row = 0;
for lyr = lyr_list
    for n = n_list
        row = row + 1;
        data = load(fullfile(dataset_dir, ...
            sprintf('lyr%02dn%02d_%s.mat', lyr, n, actv_name)));
        J_f = center_jacobian(data, zc, actv_name);
        A = data.A;
        BJ = data.B * J_f;
        kappa_depth(row) = lyr;
        kappa_width(row) = n;
        kappa_value(row) = norm(A + BJ, 2) / (norm(A, 2) + norm(BJ, 2));
        fprintf('depth %2d, width %3d: kappa = %.4f\n', lyr, n, kappa_value(row));
    end
end

kappa_table = table(kappa_depth, kappa_width, kappa_value, ...
    'VariableNames', {'depth', 'width', 'kappa'});
writetable(kappa_table, fullfile(results_dir, 'cancellation_kappa.csv'));

%% Gain over EGL-match

iso = readtable(isolation_file, 'TextType', 'string');
gain = iso.L_EGL_match ./ iso.L_ours;
kappa_of_row = nan(height(iso), 1);
for k = 1:height(iso)
    match = kappa_depth == iso.depth(k) & kappa_width == iso.width(k);
    if any(match)
        kappa_of_row(k) = kappa_value(match);
    end
end
gain_table = table(iso.depth, iso.width, iso.variant, iso.deltaz, ...
    kappa_of_row, gain, ...
    'VariableNames', {'depth', 'width', 'variant', 'deltaz', 'kappa', 'gain'});
writetable(gain_table, fullfile(results_dir, 'cancellation_gain.csv'));

%% Relation per variant and radius

variants = unique(iso.variant, 'stable');
radii = unique(iso.deltaz);
out_variant = strings(0, 1);
out_deltaz = zeros(0, 1);
out_count = zeros(0, 1);
out_rho = zeros(0, 1);
out_low = zeros(0, 1);
out_high = zeros(0, 1);

fprintf('\n%-6s %-7s %4s %10s %18s %18s\n', 'var', 'deltaz', 'n', ...
    'Spearman', 'median gain (low)', 'median gain (high)');
for v = 1:numel(variants)
    for r = 1:numel(radii)
        pick = iso.variant == variants(v) & iso.deltaz == radii(r) ...
            & isfinite(gain) & gain > 0 & isfinite(kappa_of_row);
        x = kappa_of_row(pick);
        y = gain(pick);
        if numel(x) < 3
            continue;
        end
        rho = spearman(x, y);
        [~, order] = sort(x);
        half = floor(numel(x) / 2);
        low_gain = median(y(order(1:half)));          % smallest kappa
        high_gain = median(y(order(end-half+1:end)));  % largest kappa
        out_variant(end+1, 1) = variants(v); %#ok<SAGROW>
        out_deltaz(end+1, 1) = radii(r); %#ok<SAGROW>
        out_count(end+1, 1) = numel(x); %#ok<SAGROW>
        out_rho(end+1, 1) = rho; %#ok<SAGROW>
        out_low(end+1, 1) = low_gain; %#ok<SAGROW>
        out_high(end+1, 1) = high_gain; %#ok<SAGROW>
        fprintf('%-6s %-7g %4d %10.3f %18.4g %18.4g\n', variants(v), ...
            radii(r), numel(x), rho, low_gain, high_gain);
    end
end

relation_table = table(out_variant, out_deltaz, out_count, out_rho, ...
    out_low, out_high, 'VariableNames', {'variant', 'deltaz', 'num_networks', ...
    'spearman_kappa_gain', 'median_gain_low_kappa', 'median_gain_high_kappa'});
writetable(relation_table, fullfile(results_dir, 'cancellation_relation.csv'));
fprintf('\nkappa range: [%.4f, %.4f], median %.4f\n', ...
    min(kappa_value), max(kappa_value), median(kappa_value));

%% Local functions

function J_f = center_jacobian(data, zc, actv_name)
    % Jacobian of the nonlinear branch f at zc.
    N = numel(data.weights);
    z = zc;
    J = eye(numel(zc));
    for i = 1:(N-1)
        W = data.weights{i};
        v = W * z + data.biases{i}(:);
        [alpha, beta] = resnn_activation_slope_range(actv_name, v, v);
        if any(abs(alpha - beta) > 1e-12)
            error('Jacobian is undefined at an activation kink.');
        end
        J = diag(0.5 * (alpha + beta)) * W * J;
        z = apply_activation(actv_name, v);
    end
    J_f = data.weights{N} * J;
end

function rho = spearman(x, y)
    % Spearman rank correlation with average ranks for ties
    % (no Statistics Toolbox needed).
    rx = average_rank(x(:));
    ry = average_rank(y(:));
    rx = rx - mean(rx);
    ry = ry - mean(ry);
    rho = (rx' * ry) / sqrt((rx' * rx) * (ry' * ry));
end

function r = average_rank(x)
    [sorted, order] = sort(x);
    r = zeros(size(x));
    k = 1;
    n = numel(x);
    while k <= n
        last = k;
        while last < n && sorted(last + 1) == sorted(k)
            last = last + 1;
        end
        r(order(k:last)) = (k + last) / 2;
        k = last + 1;
    end
end
