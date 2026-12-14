% MAIN_MNIST_RESNN_LIPLT  LipLT and LipLT-sep on the MNIST-trained ResNN.
% Plain script: press Run. Same recursion as main_random_LipLT.m, with the
% global LeakyReLU slope range [0.01, 1] and exact spectral norms.
% Output: results/mnist_resnn/LipLT_Lip.csv, LipLT_time.csv,
%         LipLT_Separate_Lip.csv, LipLT_Separate_time.csv

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);

% Settings
dataset_name = 'lyr06n64_leakyrelu.mat';
alpha = 0.01;
beta = 1;

data = load(fullfile(sim_root, 'datasets', 'mnist_resnn', dataset_name));
results_dir = fullfile(sim_root, 'results', 'mnist_resnn');
if ~exist(results_dir, 'dir'); mkdir(results_dir); end
W = data.weights; A = data.A; B = data.B;
N = numel(W);
L = N - 1;
d0 = size(W{1}, 2);
c = (alpha + beta) / 2;
s = (beta - alpha) / 2;
modes = {'joint', 'separate'};
Lip_est = NaN(1, 2);
Time_used = NaN(1, 2);

for mode_index = 1:2
    tic;
    WL = cell(1, L + 1); Hhat = cell(1, L); G = cell(1, L);
    if strcmp(modes{mode_index}, 'joint')
        d1 = size(W{1}, 1);
        WL{1} = W{1};
        G{1} = [zeros(d0, d1); eye(d1)];
        Hhat{1} = [eye(d0); zeros(d1, d0)] + c * G{1} * WL{1};
        for k = 2:L
            d_prev = size(W{k}, 2);
            d_k = size(W{k}, 1);
            WL{k} = [zeros(d_k, d0), W{k}];
            G{k} = [zeros(d0, d_k); eye(d_k)];
            Hhat{k} = [eye(d0), zeros(d0, d_prev); ...
                       zeros(d_k, d0 + d_prev)] + c * G{k} * WL{k};
        end
        WL{L + 1} = [A, B * W{N}];
    else
        for k = 1:L
            WL{k} = W{k};
            G{k} = eye(size(W{k}, 1));
            Hhat{k} = c * WL{k};
        end
        WL{L + 1} = B * W{N};
    end

    m = zeros(1, L + 1);
    m(1) = norm(WL{1}, 2);
    for k = 1:L
        T = WL{k + 1};
        coupled_sum = 0;
        for j = k:-1:1
            coupled_sum = coupled_sum + norm(T * G{j}, 2) * m(j);
            T = T * Hhat{j};
        end
        m(k + 1) = norm(T, 2) + s * coupled_sum;
    end
    if strcmp(modes{mode_index}, 'joint')
        Lip_est(mode_index) = m(L + 1);
    else
        Lip_est(mode_index) = norm(A, 2) + m(L + 1);
    end
    Time_used(mode_index) = toc;
end

writematrix(Lip_est(1), fullfile(results_dir, 'LipLT_Lip.csv'));
writematrix(Time_used(1), fullfile(results_dir, 'LipLT_time.csv'));
writematrix(Lip_est(2), fullfile(results_dir, 'LipLT_Separate_Lip.csv'));
writematrix(Time_used(2), fullfile(results_dir, 'LipLT_Separate_time.csv'));
fprintf('LipLT = %g (%.2f s) | LipLT-sep = %g (%.2f s)\n', ...
    Lip_est(1), Time_used(1), Lip_est(2), Time_used(2));
