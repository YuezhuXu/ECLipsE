function calculate_center_jacobian_norms()
%CALCULATE_CENTER_JACOBIAN_NORMS Store the Jacobian norm at the ball center.
%   The output matrices follow the same width-by-depth layout as the
%   estimator result files.

root_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(root_dir, 'Ours', 'utils'));
addpath(fullfile(root_dir, 'Ours', 'ResNN_core'));

zc = [-8.8; 12.7; -1.1; 20.3; 5.4];
configs = {
    'random_AId_elu', [2, 5, 10, 20, 30], [20, 30, 40, 50], 'elu';
    'random_full_leakyrelu', [20, 30, 40, 50, 60], ...
        [40, 60, 80, 100], 'leakyrelu'
};

for config_index = 1:size(configs, 1)
    subfolder = configs{config_index, 1};
    layer_list = configs{config_index, 2};
    neuron_list = configs{config_index, 3};
    activation = configs{config_index, 4};
    dataset_dir = fullfile(root_dir, 'datasets', subfolder);
    results_dir = fullfile(root_dir, 'results', subfolder);

    if ~isfolder(results_dir)
        mkdir(results_dir);
    end

    jacobian_norms = NaN(numel(neuron_list), numel(layer_list));
    for layer_index = 1:numel(layer_list)
        num_layers = layer_list(layer_index);
        for neuron_index = 1:numel(neuron_list)
            num_neurons = neuron_list(neuron_index);
            dataset_name = sprintf( ...
                'lyr%02dn%02d_%s.mat', ...
                num_layers, num_neurons, activation);
            data = load(fullfile(dataset_dir, dataset_name));

            z = zc;
            J = eye(numel(zc));
            for layer = 1:(numel(data.weights) - 1)
                W = data.weights{layer};
                v = W * z + data.biases{layer}(:);
                [alpha, beta] = resnn_activation_slope_range( ...
                    activation, v, v);
                if any(abs(alpha - beta) > 1e-12)
                    error( ...
                        'CenterJacobian:ActivationKink', ...
                        'The center lies at an activation kink.');
                end

                J = diag(0.5 * (alpha + beta)) * W * J;
                z = apply_activation(activation, v);
            end

            J_branch = data.weights{end} * J;
            J_resnn = data.A + data.B * J_branch;
            jacobian_norms(neuron_index, layer_index) = ...
                norm(J_resnn, 2);
        end
    end

    writematrix( ...
        jacobian_norms, ...
        fullfile(results_dir, 'Jacobnorm_norm.csv'));
end
end
