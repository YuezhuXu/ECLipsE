% MAIN_MNIST_RESNN_SAMPLEDJACOBIANLOWERBOUND  Center Jacobian norm and
% sampled lower bound on the local Lipschitz constant of the MNIST-trained
% ResNN. Plain script: press Run.
% ||J_g(z)||_2 is evaluated exactly (by a backward pass, since d0 = 784) at
% the center, at num_samples points uniform in the ball, and at num_samples
% points uniform on the sphere. The largest value is recorded.
% Output: results/mnist_resnn/Jacobnorm_norm.csv,
%         SampledJacobianLowerBound_<Lip|time>_dz*.csv

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);

% Settings
dataset_name = 'lyr06n64_leakyrelu.mat';
deltaz_list = [0.1, 0.5, 1.0];
num_samples = 1e5;      % points in the ball, and again on the sphere
rng_seed = 0;           % reset for every radius
chunk_size = 1e3;       % points per batch

data = load(fullfile(sim_root, 'datasets', 'mnist_resnn', dataset_name));
center = load(fullfile(sim_root, 'datasets', 'mnist_resnn', 'mnist_center.mat'));
results_dir = fullfile(sim_root, 'results', 'mnist_resnn');
if ~exist(results_dir, 'dir'); mkdir(results_dir); end
W = data.weights; b = data.biases; A = data.A; B = data.B;
zc = center.zc(:);
N = numel(W);
d0 = numel(zc);
dy = size(A, 1);

for dz = deltaz_list
    dz_tag = ['dz', strrep(sprintf('%g', dz), '.', '')];
    tic;
    rng(rng_seed);
    num_points = 2 * num_samples + 1;     % 1 = center, then ball, then sphere
    best = 0;
    for first = 1:chunk_size:num_points
        idx = first:min(first + chunk_size - 1, num_points);
        m = numel(idx);
        direction = randn(d0, m);
        direction = direction ./ vecnorm(direction);
        radius = dz * ones(1, m);                                   % sphere
        in_ball = idx >= 2 & idx <= num_samples + 1;
        radius(in_ball) = dz * rand(1, nnz(in_ball)) .^ (1 / d0);   % ball
        radius(idx == 1) = 0;                                       % center
        x = zc + direction .* radius;
        slopes = cell(1, N - 1);
        for i = 1:(N - 1)
            pre = W{i} * x + b{i}(:);
            x = max(pre, 0.01 * pre);
            slopes{i} = ones(size(pre));
            slopes{i}(pre <= 0) = 0.01;
        end
        R = repmat(B * W{N}, m, 1);                                 % dy*m x d_{N-1}
        for i = (N - 1):-1:1
            R = (R .* repelem(slopes{i}', dy, 1)) * W{i};
        end
        J = R + repmat(A, m, 1);                                    % dy*m x d0
        sv = pagesvd(reshape(J', d0, dy, m));
        norms = squeeze(sv(1, 1, :));
        best = max(best, max(norms));
        if first == 1
            center_norm = norms(1);
        end
    end
    time_used = toc;
    writematrix(best, fullfile(results_dir, ['SampledJacobianLowerBound_Lip_' dz_tag '.csv']));
    writematrix(time_used, fullfile(results_dir, ['SampledJacobianLowerBound_time_' dz_tag '.csv']));
    fprintf('%s center Jacobian = %g | sampled lower bound = %g | %.1f s\n', ...
        dz_tag, center_norm, best, time_used);
end
writematrix(center_norm, fullfile(results_dir, 'Jacobnorm_norm.csv'));
