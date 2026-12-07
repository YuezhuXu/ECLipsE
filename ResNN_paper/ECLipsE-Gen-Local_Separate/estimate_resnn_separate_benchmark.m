function [Lip, info] = estimate_resnn_separate_benchmark( ...
    weights, biases, A, B, zc, deltaz, activation, algo)
%ESTIMATE_RESNN_SEPARATE_BENCHMARK Branch-separated ECLipsE-Gen-Local.
%   Returns ||A|| + ||B|| * L_f, where L_f is the ECLipsE-Gen-Local
%   estimate of the nonlinear branch f. Fallbacks of Acc and Fast are
%   counted from the solver log. The CVX solver is set by the caller.

root_dir = fileparts(mfilename('fullpath'));
matlab_dir = fullfile(root_dir, 'ECLipsE_Gen_Local_matlab');
addpath(matlab_dir);
addpath(fullfile(matlab_dir, 'utils'));

zc = zc(:);
weights = weights(:).';
biases = biases(:).';
biases = cellfun(@(b) b(:), biases, 'UniformOutput', false);

epsilon = deltaz;

time_start = tic;
solver_output = evalc([ ...
    '[FNN_Lip, alphas, betas, eclipse_time, ext] = ' ...
    'Get_Lip_estimates(weights, biases, activation, zc, epsilon, algo);']);
if strcmpi(algo, 'CF')
    fallback_count = 0;
else
    fallback_count = count(solver_output, 'Failed in initial try.');
end
fallback_used = fallback_count > 0;
A_norm = norm(A, 2);
B_norm = norm(B, 2);
time_used = toc(time_start);

valid = ext == 0 && isfinite(FNN_Lip) && FNN_Lip >= 0;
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
info.alphas = alphas;
info.betas = betas;
info.time_used = time_used;
info.exit_code = ext;
info.fallback_used = fallback_used;
info.fallback_count = fallback_count;
end
