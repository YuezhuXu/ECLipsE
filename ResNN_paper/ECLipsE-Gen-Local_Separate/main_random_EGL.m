function main_random_EGL( ...
    zc, deltaz_list, lyr_list, n_list, activation, subfolder)
%MAIN_RANDOM_EGL Run branch-separated ECLipsE-Gen-Local on one random grid.
%   Writes, for each variant and radius, the estimates, computation times,
%   and fallback counts under results/<subfolder>/. The SDPs are solved
%   with SeDuMi through CVX.

root_dir = fileparts(mfilename('fullpath'));
addpath(root_dir);

matlab_dir = fullfile(root_dir, 'ECLipsE_Gen_Local_matlab');
addpath(matlab_dir);
addpath(fullfile(matlab_dir, 'utils'));
cvx_solver sedumi

zc = zc(:);
deltaz_tags = arrayfun(@(x) ...
    ['dz', strrep(sprintf('%g', x), '.', '')], ...
    deltaz_list, 'UniformOutput', false);
algo_list = {'Acc', 'Fast', 'CF'};

project_dir = fileparts(root_dir);
dataset_dir = fullfile(project_dir, 'datasets', subfolder);
results_dir = fullfile(project_dir, 'results', subfolder);
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

disp('Start separate ECLipsE-Gen-Local estimation for ResNNs.')
for dz_index = 1:numel(deltaz_list)
    deltaz = deltaz_list(dz_index);
    deltaz_tag = deltaz_tags{dz_index};
    fprintf('Input radius: %g (%s)\n', deltaz, deltaz_tag);

    for algo_index = 1:numel(algo_list)
        algo = algo_list{algo_index};
        result_count = numel(lyr_list) * numel(n_list);
        dataset_names = cell(result_count, 1);
        Lip_values = NaN(result_count, 1);
        time_values = NaN(result_count, 1);
        fallback_values = zeros(result_count, 1);
        result_index = 0;

        for lyr = lyr_list
            for n = n_list
                result_index = result_index + 1;
                dataset_name = sprintf( ...
                    'lyr%02dn%02d_%s.mat', lyr, n, activation);
                dataset_path = fullfile(dataset_dir, dataset_name);
                if ~isfile(dataset_path)
                    error('ECLipsEGenLocal:MissingDataset', ...
                          'Missing dataset %s.', dataset_name);
                end
                clear Lip info
                [Lip, info] = run_one_estimation( ...
                    dataset_path, zc, deltaz, activation, algo);

                dataset_names{result_index} = dataset_name;
                Lip_values(result_index) = Lip;
                if info.valid
                    time_values(result_index) = info.time_used;
                else
                    time_values(result_index) = NaN;
                end
                fallback_values(result_index) = info.fallback_count;

                fprintf(['%s | %-4s | fallback=%d | valid=%d | ' ...
                         'Lip=%g | time=%g s\n'], ...
                        dataset_name, algo, info.fallback_count, ...
                        info.valid, Lip, info.time_used);
                clear Lip info
            end
        end

        Lip_matrix = reshape(Lip_values, ...
            numel(n_list), numel(lyr_list));
        time_matrix = reshape(time_values, ...
            numel(n_list), numel(lyr_list));
        fallback_matrix = reshape(fallback_values, ...
            numel(n_list), numel(lyr_list));
        name_prefix = sprintf( ...
            'ECLipsE_Gen_Local_Separate_%s', algo);

        writematrix(Lip_matrix, fullfile(results_dir, ...
            sprintf('%s_Lip_%s.csv', name_prefix, deltaz_tag)));
        writematrix(time_matrix, fullfile(results_dir, ...
            sprintf('%s_time_%s.csv', name_prefix, deltaz_tag)));
        writematrix(fallback_matrix, fullfile(results_dir, ...
            sprintf('%s_fallback_times_%s.csv', ...
                    name_prefix, deltaz_tag)));
    end
end
end


function [Lip, info] = run_one_estimation( ...
    dataset_path, zc, deltaz, activation, algo)
data = load(dataset_path);
clear_cvx_state();
[Lip, info] = estimate_resnn_separate_benchmark( ...
    data.weights, data.biases, data.A, data.B, ...
    zc, deltaz, activation, algo);
clear_cvx_state();
end


function clear_cvx_state()
if exist('cvx_clear', 'file') == 0
    return
end
try
    cvx_clear
catch
end
end
