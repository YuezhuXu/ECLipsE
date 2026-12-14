% MAIN_MNIST_RESNN_LIPSDP  Branch-separated LipSDP, ||A|| + ||B|| * L_f,
% on the MNIST-trained ResNN. Plain script: press Run.
% Output: results/mnist_resnn/LipSDP_Separate_<Lip|time>_<neuron|layer>.csv

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);
addpath(here);

% Settings
dataset_name = 'lyr06n64_leakyrelu.mat';
activation = 'leakyrelu';
formulation_list = {'neuron', 'layer'};

data = load(fullfile(sim_root, 'datasets', 'mnist_resnn', dataset_name));
results_dir = fullfile(sim_root, 'results', 'mnist_resnn');
if ~exist(results_dir, 'dir'); mkdir(results_dir); end

for f = 1:numel(formulation_list)
    formulation = formulation_list{f};
    [Lip, info] = estimate_resnn_LipSDP_seperate_benchmark( ...
        data.weights, data.A, data.B, activation, formulation);
    writematrix(Lip, fullfile(results_dir, ['LipSDP_Separate_Lip_' formulation '.csv']));
    writematrix(info.time_used, fullfile(results_dir, ['LipSDP_Separate_time_' formulation '.csv']));
    fprintf('LipSDP-sep-%s = %g | %.1f s | %s\n', formulation, Lip, ...
        info.time_used, info.failure_reason);
end
