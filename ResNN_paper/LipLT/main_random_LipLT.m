% MAIN_RANDOM_LIPLT  LipLT on the random grids for g(z) = A z + B f(z).
% Plain script: press Run.
%
% LipLT (Fazlyab et al., NeurIPS 2023) bounds networks of the form
%   x_{k+1} = H_k x_k + G_k phi(W_k x_k),  y = W_L x_L,
% through the recursion, with Hhat_k = H_k + (alpha + beta)/2 G_k W_k,
%   m_0 = ||W_0||,
%   m_{k+1} = ||W_{k+1} Hhat_k ... Hhat_0||
%             + (beta - alpha)/2 sum_j ||W_{k+1} Hhat_k ... Hhat_{j+1} G_j|| m_j.
% The ResNN is written with the augmented state x_k = [z; u_k], L = N - 1:
%   k = 0      : H_0 = [I; 0],        G_0 = [0; I],  W_0 = W_1,
%   k = 1..L-1 : H_k = blkdiag(I, 0), G_k = [0; I],  W_k = [0, W_{k+1}],
%   output     : W_L = [A, B W_N].
% LipLT-sep is sigma_max(A) plus LipLT of the branch with last weight B W_N
% (H = 0, G = I). It is used to check the implementation against the
% authors' code (validate_against_crm_liplt.py).
% Spectral norms are exact, with the global slope ranges [alpha, beta].
%
% Output per grid (rows = widths, columns = depths) in results/<grid>/:
%   LipLT_Lip.csv, LipLT_time.csv,
%   LipLT_Separate_Lip.csv, LipLT_Separate_time.csv

clear; clc;
root_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(root_dir);

grids = struct( ...
    'subfolder',  {'random_AId_elu',   'random_full_leakyrelu'}, ...
    'activation', {'elu',              'leakyrelu'}, ...
    'layers',     {[2 5 10 20 30],     [20 30 40 50 60]}, ...
    'neurons',    {[20 30 40 50],      [40 60 80 100]}, ...
    'alpha',      {0,                  0.01}, ...
    'beta',       {1,                  1});
modes = {'joint', 'separate'};

for g = 1:numel(grids)
    gr = grids(g);
    dataset_dir = fullfile(project_dir, 'datasets', gr.subfolder);
    results_dir = fullfile(project_dir, 'results', gr.subfolder);
    c = (gr.alpha + gr.beta) / 2;
    s = (gr.beta - gr.alpha) / 2;
    Lip_est = NaN(numel(gr.neurons), numel(gr.layers), 2);
    Time_used = NaN(numel(gr.neurons), numel(gr.layers), 2);

    for lyr_index = 1:numel(gr.layers)
        for n_index = 1:numel(gr.neurons)
            dataset_name = sprintf('lyr%02dn%02d_%s.mat', ...
                gr.layers(lyr_index), gr.neurons(n_index), gr.activation);
            data = load(fullfile(dataset_dir, dataset_name));
            W = data.weights; A = data.A; B = data.B;
            N = numel(W);
            L = N - 1;
            d0 = size(W{1}, 2);

            for mode_index = 1:2
                tic;
                % LipLT layers (MATLAB index k is index k - 1 above)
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

                % Recursion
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
                    Lip_est(n_index, lyr_index, 1) = m(L + 1);
                else
                    Lip_est(n_index, lyr_index, 2) = norm(A, 2) + m(L + 1);
                end
                Time_used(n_index, lyr_index, mode_index) = toc;
            end

            fprintf('%s | LipLT = %g | LipLT-sep = %g\n', dataset_name, ...
                Lip_est(n_index, lyr_index, 1), Lip_est(n_index, lyr_index, 2));
        end
    end

    writematrix(Lip_est(:, :, 1), fullfile(results_dir, 'LipLT_Lip.csv'));
    writematrix(Time_used(:, :, 1), fullfile(results_dir, 'LipLT_time.csv'));
    writematrix(Lip_est(:, :, 2), fullfile(results_dir, 'LipLT_Separate_Lip.csv'));
    writematrix(Time_used(:, :, 2), fullfile(results_dir, 'LipLT_Separate_time.csv'));
end
