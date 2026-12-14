function main_random_GLipSDP(lyrs, neurons, activation, subfolder)
%MAIN_RANDOM_GLIPSDP Run GLipSDP on one identity-skip random grid.
%   Writes the estimates and computation times under results/<subfolder>/.

if nargin ~= 4
    error('GLipSDP:InvalidInput', ...
          'Expected lyrs, neurons, activation, and subfolder.');
end

root_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(root_dir);
addpath(fullfile(root_dir, 'utils'));

data_dir = fullfile(project_dir, 'datasets', subfolder);
results_dir = fullfile(project_dir, 'results', subfolder);
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

Lip_est = NaN(length(neurons), length(lyrs));
Time_used = NaN(length(neurons), length(lyrs));

for lyr_index = 1:length(lyrs)
    lyr = lyrs(lyr_index);
    for n_index = 1:length(neurons)
        n = neurons(n_index);
        dataset_name = sprintf('lyr%02dn%02d_%s.mat', ...
                               lyr, n, activation);
        dataset_path = fullfile(data_dir, dataset_name);
        if ~isfile(dataset_path)
            error('GLipSDP:MissingDataset', ...
                  'Missing %s. Run generate_random_datasets first.', ...
                  dataset_name);
        end
        data = load(dataset_path);

        if size(data.A, 1) ~= size(data.A, 2) || ...
                norm(data.A - eye(size(data.A)), 'fro') > 1e-12
            error('GLipSDP:NonIdentitySkip', ...
                  'main_random_GLipSDP requires A = I in %s.', ...
                  dataset_name);
        end

        % g(z) = z + B*f(z): absorb B into the final affine weight.
        branch_weights = data.weights;
        branch_weights{end} = data.B * branch_weights{end};

        NN = init_NN;
        NN.layers = {'res_fc'};
        NN.weights = {branch_weights};

        [Lip_GLipSDP, info_GLipSDP, time_GLipSDP] = LipEst(NN);
        solver_ok = contains( ...
            lower(info_GLipSDP), 'successfully solved');
        valid = solver_ok && isfinite(Lip_GLipSDP) && ...
            Lip_GLipSDP >= 0;
        if ~valid
            Lip_GLipSDP = NaN;
        end

        Lip_est(n_index, lyr_index) = Lip_GLipSDP;
        if valid
            Time_used(n_index, lyr_index) = time_GLipSDP;
        else
            Time_used(n_index, lyr_index) = NaN;
        end

        fprintf('%s | valid=%d | Lip=%g | time=%g s | %s\n', ...
                dataset_name, valid, Lip_GLipSDP, time_GLipSDP, ...
                info_GLipSDP);
    end
end

writematrix(Lip_est, fullfile(results_dir, 'GLipSDP_Lip.csv'));
writematrix(Time_used, fullfile(results_dir, 'GLipSDP_time.csv'));

close all
end
