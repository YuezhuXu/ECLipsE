function cand = resnn_solve_hidden_cf(M, W, Wnext, alpha, beta, opts)
%RESNN_SOLVE_HIDDEN_CF Construct the theoretically feasible CF stage.

try
    [Lambda, alpha_used, beta_used, T] = ...
        resnn_closed_form_multiplier(M, W, alpha, beta, opts);

    X = 0.5 * (M + M');
    R = 0.5 * W' * diag(alpha_used + beta_used) * Lambda;
    lambda = Lambda(1, 1);
    Mnext = lambda * (eye(size(Lambda)) - 0.25 * lambda * T);
    Mnext = 0.5 * (Mnext + Mnext');
    if all(isfinite(Mnext(:)))
        eig_M = eig(Mnext);
        min_eig_M = min(real(eig_M));
    else
        min_eig_M = -Inf;
    end
    okM = isfinite(min_eig_M) && (min_eig_M > 0);
    if ~okM
        error('ResNNLip:InvalidHiddenCFCandidate', ...
              ['The reconstructed hidden CF metric is not strictly ' ...
               'positive definite. min eig = %.3e.'], min_eig_M);
    end

    [c_cert, c_info] = resnn_certified_hidden_c(Mnext, Wnext);
    if ~c_info.valid
        error('ResNNLip:InvalidHiddenCFCandidate', ...
              'The hidden CF score could not be computed.');
    end

    cand = resnn_empty_candidate();
    cand.valid = true;
    cand.manual_certificate_ok = true;
    cand.mode = 'C';
    cand.selected_variant = 'CF';
    cand.cvx_status = 'not_run_closed_form';
    cand.Lambda = Lambda;
    cand.X = X;
    cand.R = R;
    cand.M = Mnext;
    cand.Mnext = Mnext;
    cand.min_eig_M = min_eig_M;
    cand.min_eig_Mnext = min_eig_M;
    cand.okM = okM;
    cand.alpha = alpha_used;
    cand.beta = beta_used;
    cand.c = c_cert;
catch ME
    cand = resnn_empty_candidate();
    cand.mode = 'C';
    cand.selected_variant = 'CF';
    cand.cvx_status = 'not_run_closed_form';
    cand.failure_reason = format_exception(ME);
end
end
