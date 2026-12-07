function stage = resnn_stage_record( ...
    layer, W, v_center, lo, hi, alpha_original, beta_original, ...
    requested_mode, M_before, candidate, Gamma, Omega, opts)
%RESNN_STAGE_RECORD Assemble one diagnostic stage record.

stage.layer = layer;
stage.W_effective = W;
stage.center = v_center;
stage.pre_low = lo;
stage.pre_high = hi;
stage.alpha_original = alpha_original;
stage.beta_original = beta_original;
if isempty(candidate.alpha)
    stage.alpha_used = alpha_original;
    stage.beta_used = beta_original;
else
    stage.alpha_used = candidate.alpha;
    stage.beta_used = candidate.beta;
end
stage.requested_variant = resnn_mode_name(requested_mode);
stage.selected_variant = candidate.selected_variant;
stage.Lambda = candidate.Lambda;
stage.M_before = M_before;
if isempty(candidate.Mnext)
    stage.M_after = M_before;
else
    stage.M_after = candidate.Mnext;
end
stage.X = candidate.X;
stage.R = candidate.R;
stage.c = candidate.c;
stage.c_solver = candidate.c_solver;
stage.cvx_status = candidate.cvx_status;
stage.solver_ok = candidate.solver_ok;
stage.manual_certificate_ok = candidate.manual_certificate_ok;
stage.min_eig_X = candidate.min_eig_X;
stage.min_eig_M_after = candidate.min_eig_Mnext;
stage.min_eig_certificate = candidate.min_eig_K;
stage.psd_tolerance = candidate.psd_tolerance_K;
stage.lambda_cap = opts.lambda_cap;
stage.fallback = candidate.fallback;
stage.Gamma = Gamma;
stage.Omega = Omega;
end
