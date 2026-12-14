% MAIN_RANDOM_SAMPLEDJACOBIANLOWERBOUND  Sampled lower bound on the local
% Lipschitz constant max_{z in B(zc, dz)} ||J_g(z)||_2 for the random grids.
% Plain script: press Run (after calculate_center_jacobian_norms).
%
% For each network and radius, ||J_g(z)||_2 is evaluated exactly, with
% J_g = A + B W_N D_{N-1} W_{N-1} ... D_1 W_1 and D_i = diag(phi'(v_i)),
% at the center, at num_samples points uniform in the ball, and at
% num_samples points uniform on the sphere. The largest value is recorded.
% Output per grid (rows = widths, columns = depths) in results/<grid>/:
%   SampledJacobianLowerBound_Lip_dz*.csv, SampledJacobianLowerBound_time_dz*.csv

clear; clc;
root_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(root_dir);

% Settings
num_samples = 1e5;      % points in the ball, and again on the sphere
rng_seed = 0;           % reset for every network and radius
chunk_size = 1e4;       % points per forward pass
zc = [-8.8; 12.7; -1.1; 20.3; 5.4];
deltaz_list = [0.1, 1, 10];
grids = struct( ...
    'subfolder',  {'random_AId_elu',   'random_full_leakyrelu'}, ...
    'activation', {'elu',              'leakyrelu'}, ...
    'layers',     {[2 5 10 20 30],     [20 30 40 50 60]}, ...
    'neurons',    {[20 30 40 50],      [40 60 80 100]});

d0 = numel(zc);
for g = 1:numel(grids)
    gr = grids(g);
    dataset_dir = fullfile(project_dir, 'datasets', gr.subfolder);
    results_dir = fullfile(project_dir, 'results', gr.subfolder);
    center_norm = NaN(numel(gr.neurons), numel(gr.layers));

    for dz = deltaz_list
        dz_tag = ['dz', strrep(sprintf('%g', dz), '.', '')];
        Lip_lower = NaN(numel(gr.neurons), numel(gr.layers));
        Time_used = NaN(numel(gr.neurons), numel(gr.layers));

        for lyr_index = 1:numel(gr.layers)
            for n_index = 1:numel(gr.neurons)
                dataset_name = sprintf('lyr%02dn%02d_%s.mat', ...
                    gr.layers(lyr_index), gr.neurons(n_index), gr.activation);
                data = load(fullfile(dataset_dir, dataset_name));
                W = data.weights; b = data.biases; A = data.A;
                BWN = data.B * W{end};
                N = numel(W);

                tic;
                rng(rng_seed);
                U = randn(d0, num_samples);
                U = U ./ vecnorm(U);
                r = dz * rand(1, num_samples) .^ (1 / d0);
                V = randn(d0, num_samples);
                V = V ./ vecnorm(V);
                points = [zc, zc + U .* r, zc + dz * V];

                best = 0;
                for first = 1:chunk_size:size(points, 2)
                    idx = first:min(first + chunk_size - 1, size(points, 2));
                    m = numel(idx);
                    x = points(:, idx);
                    J = repmat(eye(d0), 1, m);
                    for i = 1:(N - 1)
                        v = W{i} * x + b{i}(:);
                        if strcmp(gr.activation, 'leakyrelu')
                            x = max(v, 0.01 * v);
                            slope = ones(size(v)); slope(v <= 0) = 0.01;
                        else
                            x = v; neg = v < 0;
                            x(neg) = expm1(v(neg));
                            slope = ones(size(v)); slope(neg) = exp(v(neg));
                        end
                        J = (W{i} * J) .* repelem(slope, 1, d0);
                    end
                    Jg = reshape(A, [], d0, 1) + ...
                        reshape(BWN * J, size(A, 1), d0, m);
                    sv = pagesvd(Jg);
                    norms = squeeze(sv(1, 1, :));
                    best = max(best, max(norms));
                    if first == 1
                        center_norm(n_index, lyr_index) = norms(1);
                    end
                end
                Time_used(n_index, lyr_index) = toc;
                Lip_lower(n_index, lyr_index) = best;

                fprintf('%s %s | sampled lower bound = %g | center = %g | time = %g s\n', ...
                    dataset_name, dz_tag, best, ...
                    center_norm(n_index, lyr_index), Time_used(n_index, lyr_index));
            end
        end

        writematrix(Lip_lower, fullfile(results_dir, ...
            ['SampledJacobianLowerBound_Lip_' dz_tag '.csv']));
        writematrix(Time_used, fullfile(results_dir, ...
            ['SampledJacobianLowerBound_time_' dz_tag '.csv']));
    end

    jac_center = readmatrix(fullfile(results_dir, 'Jacobnorm_norm.csv'));
    fprintf('%s: max relative difference of center norm vs Jacobnorm_norm.csv = %.3g\n', ...
        gr.subfolder, max(abs(center_norm(:) ./ jac_center(:) - 1)));
end
