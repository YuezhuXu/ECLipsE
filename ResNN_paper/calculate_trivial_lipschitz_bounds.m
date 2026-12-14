function calculate_trivial_lipschitz_bounds()
%CALCULATE_TRIVIAL_LIPSCHITZ_BOUNDS Store the trivial bounds.
%   Writes Trivial_Lip.csv for both random grids and the MNIST-trained
%   ResNN under results/<subfolder>/.

root_dir = fileparts(mfilename('fullpath'));
configs = {
    'random_AId_elu', [2, 5, 10, 20, 30], [20, 30, 40, 50], 'elu';
    'random_full_leakyrelu', [20, 30, 40, 50, 60], ...
        [40, 60, 80, 100], 'leakyrelu';
    'mnist_resnn', 6, 64, 'leakyrelu'
};

for config_index = 1:size(configs, 1)
    subfolder = configs{config_index, 1};
    lyr_list = configs{config_index, 2};
    n_list = configs{config_index, 3};
    activation = configs{config_index, 4};
    dataset_dir = fullfile(root_dir, 'datasets', subfolder);
    results_dir = fullfile(root_dir, 'results', subfolder);
    if ~exist(results_dir, 'dir')
        mkdir(results_dir);
    end

    Lip_matrix = NaN(numel(n_list), numel(lyr_list));
    for lyr_index = 1:numel(lyr_list)
        lyr = lyr_list(lyr_index);
        for n_index = 1:numel(n_list)
            n = n_list(n_index);
            dataset_name = sprintf( ...
                'lyr%02dn%02d_%s.mat', lyr, n, activation);
            dataset_path = fullfile(dataset_dir, dataset_name);
            if ~isfile(dataset_path)
                error('TrivialLip:MissingDataset', ...
                      'Missing dataset %s.', dataset_name);
            end

            data = load(dataset_path, ...
                'weights', 'A', 'B', 'activation_slope_bound');
            weight_norms = cellfun(@(W) norm(W, 2), data.weights);
            if any(weight_norms == 0)
                branch_bound = 0;
            else
                branch_bound = exp( ...
                    (numel(data.weights) - 1) * ...
                    log(data.activation_slope_bound) + ...
                    sum(log(weight_norms)));
            end
            Lip_matrix(n_index, lyr_index) = ...
                norm(data.A, 2) + norm(data.B, 2) * branch_bound;
        end
    end

    writematrix(Lip_matrix, ...
        fullfile(results_dir, 'Trivial_Lip.csv'));
end
end
