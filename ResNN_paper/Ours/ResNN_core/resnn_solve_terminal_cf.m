function cand = resnn_solve_terminal_cf( ...
    Gamma, Omega, M, W, WN, A, B, alpha, beta, opts)
%RESNN_SOLVE_TERMINAL_CF Evaluate the closed-form terminal gain.

try
    [Lambda, alpha_used, beta_used, T] = ...
        resnn_closed_form_multiplier(M, W, alpha, beta, opts);

    Da = diag(alpha_used);
    Db = diag(beta_used);
    Ds = diag(alpha_used + beta_used);
    U = W' * Da * Lambda * Db * W;
    U = 0.5 * (U + U');
    R = 0.5 * W' * Ds * Lambda;
    Xi = M + U;
    Xi = 0.5 * (Xi + Xi');

    [Lx, flag_x] = chol(Xi, 'lower');
    if flag_x ~= 0
        error('ResNNLip:TerminalCFXiNotPD', ...
              'The terminal CF Xi matrix must be positive definite.');
    end
    Xi_inv_Gamma = Lx' \ (Lx \ Gamma);

    lambda = Lambda(1, 1);
    Mnext = lambda * (eye(size(Lambda)) - 0.25 * lambda * T);
    Mnext = 0.5 * (Mnext + Mnext');
    [Lm, flag_m] = chol(Mnext, 'lower');
    if flag_m ~= 0
        error('ResNNLip:TerminalCFMetricNotPD', ...
              'The terminal CF metric must be positive definite.');
    end

    Gamma_next = R' * Xi_inv_Gamma;
    Omega_next = Omega + Gamma' * Xi_inv_Gamma;
    Omega_next = 0.5 * (Omega_next + Omega_next');

    C = B * WN;
    C_effective = C + A * Gamma_next';
    M_inv_Ct = Lm' \ (Lm \ C_effective');
    Qg = A * Omega_next * A' + C_effective * M_inv_Ct;
    Qg = 0.5 * (Qg + Qg');
    lambda_max_Qg = max(real(eig(Qg)));
    if ~isfinite(lambda_max_Qg) || lambda_max_Qg < -opts.tol_psd_rel
        error('ResNNLip:InvalidTerminalCFGain', ...
              'The terminal CF generalized gain is invalid.');
    end
    lambda_max_Qg = max(lambda_max_Qg, 0);

    cand = resnn_empty_candidate();
    cand.mode = 'C';
    cand.selected_variant = 'CF';
    cand.cvx_status = 'not_run_closed_form';
    cand.valid = true;
    cand.manual_certificate_ok = true;
    cand.Lambda = Lambda;
    cand.X = Xi;
    cand.R = R;
    cand.Mnext = Mnext;
    cand.Gamma = Gamma_next;
    cand.Omega = Omega_next;
    cand.alpha = alpha_used;
    cand.beta = beta_used;
    cand.Qg = Qg;
    cand.lambda_max_Qg = lambda_max_Qg;
    cand.Lip = sqrt(lambda_max_Qg);
    if lambda_max_Qg == 0
        cand.F = Inf;
    else
        cand.F = 1 / lambda_max_Qg;
        cand.Lambda_scaled = cand.F * Lambda;
    end
    cand.solve_info.method = 'gamma_omega_cholesky';
catch ME
    cand = resnn_empty_candidate();
    cand.mode = 'C';
    cand.selected_variant = 'CF';
    cand.cvx_status = 'not_run_closed_form';
    cand.failure_reason = format_exception(ME);
end
end
