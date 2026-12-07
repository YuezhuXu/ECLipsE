function main_random_LipSDP(lyrs, neurons, activation, subfolder)
%MAIN_RANDOM_LIPSDP Run branch-separated LipSDP on one random grid.
%   Writes the LipSDP-neuron and LipSDP-layer estimates and computation
%   times under results/<subfolder>/. Runs longer than five minutes are
%   recorded as NaN.

if nargin ~= 4
    error('LipSDPBenchmark:InvalidInput', ...
          'Expected lyrs, neurons, activation, and subfolder.');
end

root_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(root_dir);
addpath(root_dir);

dataset_dir = fullfile(project_dir, 'datasets', subfolder);
results_dir = fullfile(project_dir, 'results', subfolder);
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

formulations = {'neuron', 'layer'};
file_suffixes = {'neuron', 'layer'};
time_limit = 5 * 60 ;

disp('Start separate LipSDP estimation for ResNNs.')
for formulation_index = 1:numel(formulations)
    formulation = formulations{formulation_index};
    file_suffix = file_suffixes{formulation_index};
    Lip_path = fullfile(results_dir, sprintf( ...
        'LipSDP_Separate_Lip_%s.csv', file_suffix));
    time_path = fullfile(results_dir, sprintf( ...
        'LipSDP_Separate_time_%s.csv', file_suffix));
    if isfile(Lip_path) && isfile(time_path)
        fprintf('Skip LipSDP-%s: existing results found.\n', formulation);
        continue
    end

    Lip_est = NaN(numel(neurons), numel(lyrs));
    Time_used = NaN(numel(neurons), numel(lyrs));

    for lyr_index = 1:numel(lyrs)
        lyr = lyrs(lyr_index);
        for n_index = 1:numel(neurons)
            n = neurons(n_index);
            dataset_name = sprintf( ...
                'lyr%02dn%02d_%s.mat', lyr, n, activation);
            dataset_path = fullfile(dataset_dir, dataset_name);
            if ~isfile(dataset_path)
                error('LipSDPBenchmark:MissingDataset', ...
                      'Missing dataset %s.', dataset_name);
            end
            data = load(dataset_path);

            [Lip, info] = estimate_resnn_LipSDP_seperate_benchmark( ...
                data.weights, data.A, data.B, activation, ...
                formulation);

            valid = info.valid && info.time_used <= time_limit;
            if valid
                Lip_est(n_index, lyr_index) = Lip;
                Time_used(n_index, lyr_index) = info.time_used;
            end

            fprintf(['%s | LipSDP-%s | valid=%d | Lip=%g | ' ...
                     'time=%g s\n'], ...
                    dataset_name, formulation, valid, ...
                    Lip_est(n_index, lyr_index), ...
                    Time_used(n_index, lyr_index));
            if ~info.valid
                fprintf('  Failure: %s\n', info.failure_reason);
            elseif info.time_used > time_limit
                fprintf('  Failure: time_limit_exceeded\n');
            end
        end
    end

    writematrix(Lip_est, Lip_path);
    writematrix(Time_used, time_path);
end
end
