% MAIN_MNIST_RESNN_EGL  Branch-separated ECLipsE-Gen-Local,
% ||A|| + ||B|| * L_f, on the MNIST-trained ResNN, with SeDuMi through CVX.
% Plain script: press Run.
% Output: results/mnist_resnn/ECLipsE_Gen_Local_Separate_
%         <Acc|Fast|CF>_<Lip|time|fallback_times>_dz*.csv

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);
addpath(here);
cvx_solver sedumi

% Settings
dataset_name = 'lyr06n64_leakyrelu.mat';
activation = 'leakyrelu';
deltaz_list = [0.1, 0.5, 1.0];
algo_list = {'Acc', 'Fast', 'CF'};

data = load(fullfile(sim_root, 'datasets', 'mnist_resnn', dataset_name));
center = load(fullfile(sim_root, 'datasets', 'mnist_resnn', 'mnist_center.mat'));
zc = center.zc(:);
results_dir = fullfile(sim_root, 'results', 'mnist_resnn');
if ~exist(results_dir, 'dir'); mkdir(results_dir); end

for dz = deltaz_list
    dz_tag = ['dz', strrep(sprintf('%g', dz), '.', '')];
    for a = 1:numel(algo_list)
        algo = algo_list{a};
        [Lip, info] = estimate_resnn_separate_benchmark( ...
            data.weights, data.biases, data.A, data.B, zc, dz, activation, algo);
        name = ['ECLipsE_Gen_Local_Separate_' algo];
        writematrix(Lip, fullfile(results_dir, [name '_Lip_' dz_tag '.csv']));
        writematrix(info.time_used, fullfile(results_dir, [name '_time_' dz_tag '.csv']));
        writematrix(info.fallback_count, fullfile(results_dir, ...
            [name '_fallback_times_' dz_tag '.csv']));
        fprintf('%s EGL-sep-%s = %g | %.1f s | fallbacks %d | valid %d\n', dz_tag, ...
            algo, Lip, info.time_used, info.fallback_count, info.valid);
    end
end
