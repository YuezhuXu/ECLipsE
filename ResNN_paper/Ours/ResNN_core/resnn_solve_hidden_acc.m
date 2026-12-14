function cand = resnn_solve_hidden_acc(M, W, Wnext, alpha, beta, opts)
%RESNN_SOLVE_HIDDEN_ACC Solve the diagonal-multiplier hidden program.

cand = resnn_empty_candidate();
cand.mode = 'A';
cand.selected_variant = 'Acc';
if exist('cvx_begin', 'file') == 0
    cand.failure_reason = 'CVX_is_required_for_Acc';
    return
end

d = size(W, 1);
Da = diag(alpha);
Db = diag(beta);
Ds = diag(alpha + beta);
stage_scale = norm(M, 2);
if ~isfinite(stage_scale) || stage_scale <= 0
    cand.failure_reason = 'invalid_acc_stage_scale';
    return
end
M_scaled = M / stage_scale;

try
    safe_cvx_clear();
    cvx_begin sdp quiet
        cvx_solver sdpt3
        variable lambda_diag(d) nonnegative
        variable c_solver nonnegative

        Lambda_expr = diag(lambda_diag);
        X_raw = M_scaled + W' * Da * Lambda_expr * Db * W;
        X_expr = 0.5 * (X_raw + X_raw');
        R_expr = 0.5 * W' * Ds * Lambda_expr;
        Gnext_expr = Wnext' * Wnext;
        pd_shift_expr = opts.tau_pd_opt_rel * ...
            (trace(Lambda_expr) / d) * eye(d);

        maximize(c_solver)
        subject to
            [Lambda_expr - c_solver * Gnext_expr - pd_shift_expr, R_expr'; ...
             R_expr, X_expr] >= 0;
    cvx_end

    Lambda_raw = stage_scale * diag(full(double(lambda_diag)));
    c_raw = stage_scale * full(double(c_solver));
    cand = resnn_reconstruct_hidden_af( ...
        M, W, Wnext, alpha, beta, Lambda_raw, c_raw, ...
        'A', cvx_status, opts);
catch ME
    failure_reason = format_exception(ME);
    safe_cvx_clear();
    cand = resnn_empty_candidate();
    cand.mode = 'A';
    cand.selected_variant = 'Acc';
    cand.cvx_status = 'exception';
    cand.failure_reason = failure_reason;
end
end
