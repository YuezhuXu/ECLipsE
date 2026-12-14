function [Lip, info] = estimate_resnn_LipSDP_seperate_benchmark( ...
    weights, A, B, activation, formulation)
%ESTIMATE_RESNN_LIPSDP_SEPERATE_BENCHMARK Branch-separated LipSDP.
%   Returns ||A|| + ||B|| * L_f, where L_f is the global LipSDP estimate
%   of the nonlinear branch f.

root_dir = fileparts(mfilename('fullpath'));
matlab_dir = fullfile(root_dir, 'LipSDP', 'matlab_engine');
addpath(matlab_dir);
addpath(fullfile(matlab_dir, 'error_messages'));

switch lower(activation)
    case 'leakyrelu'
        sector_alpha = 0.01;
        sector_beta = 1;
    case 'elu'
        sector_alpha = 0;
        sector_beta = 1;
    otherwise
        error('LipSDPBenchmark:UnsupportedActivation', ...
              'This benchmark supports leakyrelu and elu only.');
end

weights = weights(:).';
net_dims = zeros(1, numel(weights) + 1);
net_dims(1) = size(weights{1}, 2);
for i = 1:numel(weights)
    net_dims(i + 1) = size(weights{i}, 1);
end

network = struct('alpha', sector_alpha, 'beta', sector_beta);
time_start = tic;
try
    FNN_Lip = lipschitz_multi_layer( ...
        weights, formulation, false, 0, 0, net_dims, network);
    failure_reason = '';
catch ME
    FNN_Lip = NaN;
    failure_reason = sprintf('%s [%s]', ME.message, ME.identifier);
end
time_used = toc(time_start);

A_norm = norm(A, 2);
B_norm = norm(B, 2);
valid = isfinite(FNN_Lip) && FNN_Lip >= 0;
if valid
    Lip = A_norm + B_norm * FNN_Lip;
else
    Lip = NaN;
end

info = struct;
info.valid = valid;
info.FNN_Lip = FNN_Lip;
info.A_norm = A_norm;
info.B_norm = B_norm;
info.formulation = formulation;
info.time_used = time_used;
info.failure_reason = failure_reason;
end
