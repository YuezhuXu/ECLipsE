function opts = resnn_internal_options()
%RESNN_INTERNAL_OPTIONS Fixed numerical policy for the estimator.

opts.tol_strict = 1e-15;
opts.tol_psd_rel = 1e-10;
opts.tol_hidden_certificate_rel = 1e-10;
opts.tol_terminal_psd_rel = 1e-10;
opts.tau_pd_opt_rel = 1e-8;
opts.tau_pd_verify_rel = 1e-12;
opts.tol_fixed = 1e-20;
opts.lambda_cap = Inf;
end
