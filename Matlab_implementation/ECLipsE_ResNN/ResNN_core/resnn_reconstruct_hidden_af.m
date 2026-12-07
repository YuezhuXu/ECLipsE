function cand = resnn_reconstruct_hidden_af( ...
    M, W, Wnext, alpha, beta, Lambda_raw, c_solver, ...
    mode_used, solver_status, opts)
%RESNN_RECONSTRUCT_HIDDEN_AF Rebuild and manually check an Acc/Fast candidate.

cand = resnn_empty_candidate();
cand.mode = mode_used;
cand.selected_variant = resnn_mode_name(mode_used);
cand.cvx_status = solver_status;
cand.alpha = alpha(:);
cand.beta = beta(:);
cand.c_solver = c_solver;

if ~isreal(Lambda_raw) || size(Lambda_raw, 1) ~= size(Lambda_raw, 2)
    cand.failure_reason = 'invalid_multiplier_matrix';
    return
end
raw_diag = diag(Lambda_raw);
if any(~isfinite(raw_diag)) || any(raw_diag < 0)
    cand.failure_reason = 'negative_or_nonfinite_multiplier';
    return
end

Lambda = diag(min(raw_diag, opts.lambda_cap));
Da = diag(cand.alpha);
Db = diag(cand.beta);
Ds = diag(cand.alpha + cand.beta);
X = M + W' * Da * Lambda * Db * W;
X = 0.5 * (X + X');
R = 0.5 * W' * Ds * Lambda;

if all(isfinite(X(:)))
    eig_X = eig(X);
    min_eig_X = min(real(eig_X));
else
    min_eig_X = -Inf;
end
[Lx, flag] = chol(X, 'lower');
if flag == 0
    XinvR = Lx' \ (Lx \ R);
else
    XinvR = X \ R;
end
Mnext = Lambda - R' * XinvR;
M_sym = 0.5 * (Mnext + Mnext');
if all(isfinite(M_sym(:)))
    eig_M = eig(M_sym);
    min_eig_M = min(real(eig_M));
else
    min_eig_M = -Inf;
end
okM = isfinite(min_eig_M) && (min_eig_M > 0);

cand.Lambda = Lambda;
cand.X = X;
cand.R = R;
cand.M = M_sym;
cand.Mnext = M_sym;
cand.min_eig_X = min_eig_X;
cand.min_eig_M = min_eig_M;
cand.min_eig_Mnext = min_eig_M;
cand.okM = okM;
cand.valid = okM;
cand.manual_certificate_ok = okM;
if ~okM
    cand.failure_reason = 'Mnext_not_strictly_pd';
    return
end

[c_cert, c_info] = resnn_certified_hidden_c(M_sym, Wnext);
if c_info.valid
    cand.c = c_cert;
elseif isfinite(c_solver)
    cand.c = c_solver;
else
    cand.c = -Inf;
end
end
