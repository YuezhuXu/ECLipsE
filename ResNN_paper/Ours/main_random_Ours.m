function main_random_Ours(zc, deltaz_list, lyr_list, n_list, activation, subfolder)
%MAIN_RANDOM_OURS Run the proposed estimator on one random ResNN grid.
%   Runs the Acc, Fast, and CF variants for every network and radius and
%   writes, for each variant and radius, the estimates, computation times,
%   and fallback counts under results/<subfolder>/.

root_dir = fileparts(mfilename('fullpath'));
addpath(root_dir);
addpath(fullfile(root_dir, 'utils'));
addpath(fullfile(root_dir, 'ResNN_core'));

estimator = @estimate_resnn_lipschitz;

zc = zc(:);
deltaz_tags = arrayfun(@(x) ...
    ['dz', strrep(sprintf('%g', x), '.', '')], ...
    deltaz_list, 'UniformOutput', false);
variant_list = {'Acc', 'Fast', 'CF'};

project_dir = fileparts(root_dir);
dataset_dir = fullfile(project_dir, 'datasets', subfolder);
results_dir = fullfile(project_dir, 'results', subfolder);

if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

disp("Start Lipschitz estimation for ResNNs.")
for dz_index = 1:numel(deltaz_list)
    deltaz = deltaz_list(dz_index);
    deltaz_tag = deltaz_tags{dz_index};
    results = struct('dataset', {}, 'variant', {}, ...
                     'selected_variant', {}, ...
                     'selected_terminal_path', {}, ...
                     'fallback_used', {}, ...
                     'fallback_count', {}, 'Lip', {}, ...
                     'time_used', {}, 'valid', {}, 'status', {}, ...
                     'failure_reason', {});
    result_index = 0;

    fprintf('Input radius: %g (%s)\n', deltaz, deltaz_tag);
    for k = 1:numel(variant_list)
        variant = variant_list{k};
        for lyr = lyr_list
            for n = n_list
                dataset_name = sprintf( ...
                    'lyr%02dn%02d_%s.mat', lyr, n, activation);
                dataset_path = fullfile(dataset_dir, dataset_name);
                if ~isfile(dataset_path)
                    error('ResNNLip:MissingDataset', ...
                          'Missing %s. Run generate_random_datasets first.', ...
                          dataset_name);
                end
                clear Lip info stage
                [Lip, info, time_used] = run_one_estimation( ...
                    dataset_path, estimator, zc, deltaz, ...
                    activation, variant);

                fallback_count = 0;
                for stage_index = 1:numel(info.stage_history)
                    stage = info.stage_history{stage_index};
                    if ~isempty(stage) && ...
                            ~isempty(stage.selected_variant) && ...
                            ~strcmp(stage.selected_variant, variant) && ...
                            ~strcmp(stage.selected_variant, ...
                                    'AffineComposition') && ...
                            ~strcmp(stage.selected_variant, 'ExactAffine')
                        fallback_count = fallback_count + 1;
                    end
                end
                fallback_used = fallback_count > 0;

                result_index = result_index + 1;
                results(result_index).dataset = dataset_name;
                results(result_index).variant = variant;
                results(result_index).selected_variant = ...
                    info.selected_terminal_variant;
                results(result_index).selected_terminal_path = ...
                    info.selected_terminal_path;
                results(result_index).fallback_used = fallback_used;
                results(result_index).fallback_count = fallback_count;
                results(result_index).Lip = Lip;
                if info.valid
                    results(result_index).time_used = time_used;
                else
                    results(result_index).time_used = NaN;
                end
                results(result_index).valid = info.valid;
                results(result_index).status = info.status;
                results(result_index).failure_reason = ...
                    info.failure_reason;

                fprintf(['%s | requested=%-4s | selected=%-12s | ' ...
                         'fallback=%d | valid=%d | Lip=%.6g | ' ...
                         'time=%.6g s\n'], ...
                        dataset_name, variant, ...
                        info.selected_terminal_path, fallback_count, ...
                        info.valid, Lip, time_used);
                clear Lip info stage
            end
        end
    end

    % Store the estimates, times, and fallback counts of each variant.
    result_table = struct2table(results);
    for k = 1:numel(variant_list)
        variant = variant_list{k};
        variant_rows = ...
            result_table(strcmp(result_table.variant, variant), :);

        Lip_matrix = reshape(variant_rows.Lip, ...
            numel(n_list), numel(lyr_list));
        time_matrix = reshape(variant_rows.time_used, ...
            numel(n_list), numel(lyr_list));
        fallback_matrix = reshape(variant_rows.fallback_count, ...
            numel(n_list), numel(lyr_list));

        writematrix(Lip_matrix, fullfile(results_dir, ...
            sprintf('Ours_%s_Lip_%s.csv', variant, deltaz_tag)));
        writematrix(time_matrix, fullfile(results_dir, ...
            sprintf('Ours_%s_time_%s.csv', variant, deltaz_tag)));
        writematrix(fallback_matrix, fullfile(results_dir, ...
            sprintf('Ours_%s_fallback_times_%s.csv', ...
                    variant, deltaz_tag)));
    end
end
end


function [Lip, info, time_used] = run_one_estimation( ...
    dataset_path, estimator, zc, deltaz, activation, variant)
data = load(dataset_path);
safe_cvx_clear();
time_start = tic;
evalc(['[Lip, info] = estimator(' ...
    'data.weights, data.biases, data.A, data.B, ' ...
    'zc, deltaz, activation, variant);']);
time_used = toc(time_start);
safe_cvx_clear();
end
