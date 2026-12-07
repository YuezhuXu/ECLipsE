% MAIN_MNIST_RESNN_OURS  Proposed estimator on the MNIST-trained ResNN.
% Plain script: press Run.
% Output: results/mnist_resnn/
%         Ours_<Acc|Fast|CF>_<Lip|time|fallback_times>_dz*.csv

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);
addpath(here);

% Settings
dataset_name = 'lyr06n64_leakyrelu.mat';
activation = 'leakyrelu';
deltaz_list = [0.1, 0.5, 1.0];
variant_list = {'Acc', 'Fast', 'CF'};

data = load(fullfile(sim_root, 'datasets', 'mnist_resnn', dataset_name));
center = load(fullfile(sim_root, 'datasets', 'mnist_resnn', 'mnist_center.mat'));
zc = center.zc(:);
results_dir = fullfile(sim_root, 'results', 'mnist_resnn');
if ~exist(results_dir, 'dir'); mkdir(results_dir); end
no_fallback = {'AffineComposition', 'ExactAffine'};

for dz = deltaz_list
    dz_tag = ['dz', strrep(sprintf('%g', dz), '.', '')];
    for v = 1:numel(variant_list)
        variant = variant_list{v};
        tic;
        evalc(['[Lip, info] = estimate_resnn_lipschitz(data.weights, data.biases, ' ...
               'data.A, data.B, zc, dz, activation, variant);']);
        time_used = toc;
        fallback_count = 0;
        for k = 1:numel(info.stage_history)
            stage = info.stage_history{k};
            if ~isempty(stage) && ~isempty(stage.selected_variant) && ...
                    ~any(strcmp(stage.selected_variant, [{variant}, no_fallback]))
                fallback_count = fallback_count + 1;
            end
        end
        writematrix(Lip, fullfile(results_dir, ['Ours_' variant '_Lip_' dz_tag '.csv']));
        writematrix(time_used, fullfile(results_dir, ['Ours_' variant '_time_' dz_tag '.csv']));
        writematrix(fallback_count, fullfile(results_dir, ...
            ['Ours_' variant '_fallback_times_' dz_tag '.csv']));
        fprintf('%s Ours-%s = %g | %.1f s | fallbacks %d | %s\n', dz_tag, variant, ...
            Lip, time_used, fallback_count, info.status);
    end
end
