function cand = resnn_solve_terminal_fast( ...
    Gamma, Omega, M, has_prefix_stage, ...
    W, WN, A, B, alpha, beta, opts)
%RESNN_SOLVE_TERMINAL_FAST Solve the scalar terminal program.

cand = resnn_empty_candidate();
cand.mode = 'F';
cand.selected_variant = 'Fast';
if exist('cvx_begin', 'file') == 0
    cand.failure_reason = 'CVX_is_required_for_Fast';
    return
end
d = size(W, 1);
fix_mask = abs(beta - alpha) < opts.tol_fixed;
active_idx = find(~fix_mask);
fixed_idx = find(fix_mask);
d_active = numel(active_idx);
stage_scale = norm(M, 2);
if ~isfinite(stage_scale) || stage_scale <= 0
    cand.failure_reason = 'invalid_terminal_stage_scale';
    return
end
reduction.active_idx = active_idx;
reduction.fixed_idx = fixed_idx;
active_selector = sparse(d, d_active);
active_selector(active_idx, :) = speye(d_active);
try
    safe_cvx_clear();
    if d_active > 0
        cvx_begin sdp quiet
            cvx_solver sdpt3
            variable lambda_scaled_scalar nonnegative
            variable F_gain nonnegative
            if has_prefix_stage
                variable tau_prefix nonnegative
            else
                tau_prefix = 0;
            end

            Lambda_terminal_expr = active_selector * ...
                (stage_scale * lambda_scaled_scalar * ...
                speye(d_active)) * active_selector';
            Psi_expr = resnn_assemble_terminal( ...
                Gamma, Omega, M, has_prefix_stage, ...
                W, WN, A, B, alpha, beta, ...
                Lambda_terminal_expr, F_gain, tau_prefix, reduction);
            nPsi = size(Psi_expr, 1);
            pd_shift_expr = opts.tau_pd_opt_rel * ...
                (trace(Psi_expr) / nPsi) * speye(nPsi);

            maximize(F_gain)
            subject to
                Psi_expr - pd_shift_expr >= 0;
        cvx_end
    else
        cvx_begin sdp quiet
            cvx_solver sdpt3
            variable F_gain nonnegative
            if has_prefix_stage
                variable tau_prefix nonnegative
            else
                tau_prefix = 0;
            end

            Psi_expr = resnn_assemble_terminal( ...
                Gamma, Omega, M, has_prefix_stage, ...
                W, WN, A, B, alpha, beta, ...
                sparse(d, d), F_gain, tau_prefix, reduction);
            nPsi = size(Psi_expr, 1);
            pd_shift_expr = opts.tau_pd_opt_rel * ...
                (trace(Psi_expr) / nPsi) * speye(nPsi);

            maximize(F_gain)
            subject to
                Psi_expr - pd_shift_expr >= 0;
        cvx_end
    end

    lambda_scaled_scalar_raw = NaN;
    lambda_scaled_diag = zeros(d, 1);
    if d_active > 0
        lambda_scaled_scalar_raw = full(double(lambda_scaled_scalar));
        lambda_scaled_diag(active_idx) = ...
            stage_scale * lambda_scaled_scalar_raw;
    end
    Lambda_scaled_raw = diag(lambda_scaled_diag);
    F_raw = full(double(F_gain));
    tau_prefix_raw = full(double(tau_prefix));
    cand = resnn_reconstruct_terminal_af( ...
        Gamma, Omega, M, has_prefix_stage, ...
        W, WN, A, B, alpha, beta, ...
        Lambda_scaled_raw, F_raw, tau_prefix_raw, ...
        'F', cvx_status, opts, reduction);
    cand.F_raw = F_raw;
    cand.lambda_scaled_scalar_raw = lambda_scaled_scalar_raw;
    cand.active_idx = active_idx;
    cand.fixed_idx = fixed_idx;
catch ME
    failure_reason = format_exception(ME);
    safe_cvx_clear();
    cand = resnn_empty_candidate();
    cand.mode = 'F';
    cand.selected_variant = 'Fast';
    cand.cvx_status = 'exception';
    cand.failure_reason = failure_reason;
end
end
