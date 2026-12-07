% RUN_RANDOM_EXPERIMENTS  Run every method on the two random ResNN grids.
% Plain script: press Run (after generate_random_datasets).
% Ours, ECLipsE-Gen-Local, LipLT, and the sampled lower bound are run on
% both grids. LipSDP and GLipSDP are run on the identity-skip grid.
% Output: results/random_AId_elu/, results/random_full_leakyrelu/

clear; clc;
root_dir = fileparts(mfilename('fullpath'));
addpath(root_dir);
addpath(fullfile(root_dir, 'Ours'), '-begin');
addpath(fullfile(root_dir, 'ECLipsE-Gen-Local_Separate'));
addpath(fullfile(root_dir, 'LipSDP'));
addpath(fullfile(root_dir, 'GLipSDP'));

zc = [-8.8; 12.7; -1.1; 20.3; 5.4];
deltaz_list = [0.1, 1, 10];

% Moderately sized identity-skip ResNNs
lyr_list = [2, 5, 10, 20, 30];
n_list = [20, 30, 40, 50];
activation = 'elu';
subfolder = 'random_AId_elu';
main_random_Ours(zc, deltaz_list, lyr_list, n_list, activation, subfolder);
main_random_EGL(zc, deltaz_list, lyr_list, n_list, activation, subfolder);
main_random_LipSDP(lyr_list, n_list, activation, subfolder);
main_random_GLipSDP(lyr_list, n_list, activation, subfolder);

% Large-scale full-skip ResNNs
lyr_list = [20, 30, 40, 50, 60];
n_list = [40, 60, 80, 100];
activation = 'leakyrelu';
subfolder = 'random_full_leakyrelu';
main_random_Ours(zc, deltaz_list, lyr_list, n_list, activation, subfolder);
main_random_EGL(zc, deltaz_list, lyr_list, n_list, activation, subfolder);

% Center Jacobian norms, LipLT, and the sampled lower bound (both grids)
calculate_center_jacobian_norms();
run(fullfile(fileparts(mfilename('fullpath')), 'LipLT', ...
    'main_random_LipLT.m'));
run(fullfile(fileparts(mfilename('fullpath')), ...
    'SampledJacobianLowerBound', ...
    'main_random_SampledJacobianLowerBound.m'));
