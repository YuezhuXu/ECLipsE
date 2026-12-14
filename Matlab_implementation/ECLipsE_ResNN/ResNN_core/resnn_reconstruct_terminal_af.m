function cand = resnn_reconstruct_terminal_af( ...
    Gamma, Omega, M, has_prefix_stage, ...
    W, WN, A, B, alpha, beta, ...
    Lambda_scaled_raw, F_gain, tau_prefix, ...
    mode_used, solver_status, opts, reduction)
%RESNN_RECONSTRUCT_TERMINAL_AF Rebuild a terminal candidate.

if nargin < 17
    reduction = struct();
end
cand = resnn_empty_candidate();
cand.mode = mode_used;
cand.selected_variant = resnn_mode_name(mode_used);
cand.cvx_status = solver_status;
cand.alpha = alpha(:);
cand.beta = beta(:);
cand.F = F_gain;
cand.tau_prefix = tau_prefix;
cand.eta = NaN;
cand.Lambda_scaled = Lambda_scaled_raw;

if ~isreal(Lambda_scaled_raw) || ...
        size(Lambda_scaled_raw, 1) ~= size(Lambda_scaled_raw, 2) || ...
        any(~isfinite(Lambda_scaled_raw(:)))
    cand.failure_reason = 'invalid_multiplier_matrix';
    return
end
scaled_raw_diag = diag(Lambda_scaled_raw);
if any(~isfinite(scaled_raw_diag)) || any(scaled_raw_diag < 0)
    cand.failure_reason = 'negative_or_nonfinite_multiplier';
    return
end
if ~isfinite(F_gain) || F_gain <= 0
    cand.failure_reason = 'invalid_terminal_gain';
    return
end
if ~isfinite(tau_prefix) || tau_prefix < 0
    cand.failure_reason = 'invalid_prefix_multiplier';
    return
end
cand.eta = tau_prefix / F_gain;
if ~isfinite(cand.eta)
    cand.failure_reason = 'invalid_prefix_ratio';
    return
end

raw_diag = scaled_raw_diag / F_gain;
Lambda = diag(min(raw_diag, opts.lambda_cap));
Lambda_scaled = F_gain * Lambda;
Psi = resnn_assemble_terminal( ...
    Gamma, Omega, M, has_prefix_stage, ...
    W, WN, A, B, alpha, beta, ...
    Lambda_scaled, F_gain, tau_prefix, reduction);
Psi_sym = full(0.5 * (Psi + Psi'));
if all(isfinite(Psi_sym(:)))
    eig_Psi = eig(Psi_sym);
    min_eig_Psi = min(real(eig_Psi));
else
    min_eig_Psi = -Inf;
end
tol_Psi = opts.tol_terminal_psd_rel * max(norm(Psi_sym, 2), 1);
okPsi = isfinite(min_eig_Psi) && ...
    isfinite(tol_Psi) && (min_eig_Psi >= -tol_Psi);
cand.Lambda = Lambda;
cand.Lambda_scaled = Lambda_scaled;
cand.Psi = Psi_sym;
cand.terminal_stage_scale = norm(M, 2);
cand.Gamma = Gamma;
cand.Omega = Omega;
cand.min_eig_K = min_eig_Psi;
cand.psd_tolerance_K = tol_Psi;
cand.min_eig_Psi = min_eig_Psi;
cand.psd_tolerance = tol_Psi;
cand.psd_tolerance_Psi = tol_Psi;
if isfield(reduction, 'active_idx')
    cand.active_idx = reduction.active_idx;
    cand.fixed_idx = reduction.fixed_idx;
end
if okPsi
    cand.Lip = 1 / sqrt(F_gain);
    if ~isfinite(cand.Lip) || cand.Lip <= 0
        okPsi = false;
        cand.failure_reason = 'invalid_terminal_lipschitz_bound';
    end
else
    cand.failure_reason = 'terminal_certificate_not_psd';
end
cand.okPsi = okPsi;
cand.valid = okPsi;
cand.manual_certificate_ok = okPsi;
end
