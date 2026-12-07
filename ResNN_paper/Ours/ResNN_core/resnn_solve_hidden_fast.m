function cand = resnn_solve_hidden_fast(M, W, Wnext, alpha, beta, opts)
%RESNN_SOLVE_HIDDEN_FAST Solve the scalar-multiplier hidden program.

cand = resnn_empty_candidate();
cand.mode = 'F';
cand.selected_variant = 'Fast';
if exist('cvx_begin', 'file') == 0
    cand.failure_reason = 'CVX_is_required_for_Fast';
    return
end

d = size(W, 1);
Da = diag(alpha);
Db = diag(beta);
Ds = diag(alpha + beta);
Wnext_norm_sq = norm(Wnext, 2)^2;
if ~isfinite(Wnext_norm_sq)
    cand.failure_reason = 'nonfinite_Wnext_norm';
    return
end
stage_scale = norm(M, 2);
if ~isfinite(stage_scale) || stage_scale <= 0
    cand.failure_reason = 'invalid_fast_stage_scale';
    return
end
M_scaled = M / stage_scale;

try
    safe_cvx_clear();
    cvx_begin sdp quiet
        cvx_solver sdpt3
        variable lambda_scalar nonnegative
        variable c_solver nonnegative

        Lambda_expr = lambda_scalar * eye(d);
        X_raw = M_scaled + W' * Da * Lambda_expr * Db * W;
        X_expr = 0.5 * (X_raw + X_raw');
        R_expr = 0.5 * W' * Ds * Lambda_expr;
        pd_shift_expr = opts.tau_pd_opt_rel * ...
            lambda_scalar * eye(d);

        maximize(c_solver)
        subject to
            [Lambda_expr - c_solver * (Wnext' * Wnext) - ...
             pd_shift_expr, R_expr'; ...
             R_expr, X_expr] >= 0;
    cvx_end

    lambda_raw = stage_scale * full(double(lambda_scalar));
    c_raw = stage_scale * full(double(c_solver));

    cand.cvx_status = cvx_status;
    cand.c_solver = c_raw;
    cand.lambda_raw = lambda_raw;
    cand.stage_scale = stage_scale;
    if ~isfinite(lambda_raw) || lambda_raw <= 0
        cand.failure_reason = 'fast_lambda_not_strictly_positive';
        return
    end

    Lambda_raw = lambda_raw * eye(d);
    cand = resnn_reconstruct_hidden_af( ...
        M, W, Wnext, alpha, beta, Lambda_raw, c_raw, ...
        'F', cvx_status, opts);
    cand.lambda_raw = lambda_raw;
    cand.stage_scale = stage_scale;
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
