function cand = resnn_solve_terminal_acc( ...
    Gamma, Omega, M, has_prefix_stage, ...
    W, WN, A, B, alpha, beta, opts)
%RESNN_SOLVE_TERMINAL_ACC Solve the diagonal terminal program.

cand = resnn_empty_candidate();
cand.mode = 'A';
cand.selected_variant = 'Acc';
if exist('cvx_begin', 'file') == 0
    cand.failure_reason = 'CVX_is_required_for_Acc';
    return
end

d = size(W, 1);
fix_mask = abs(beta - alpha) < opts.tol_fixed;
active_mask = ~fix_mask;
active_idx = find(active_mask);
fixed_idx = find(fix_mask);
d_active = numel(active_idx);
W_active = W(active_idx, :);
alpha_active = alpha(active_idx);
beta_active = beta(active_idx);
stage_scale = norm(M, 2);
if ~isfinite(stage_scale) || stage_scale <= 0 || stage_scale^2 == 0
    cand.failure_reason = 'invalid_terminal_stage_scale';
    return
end
neuron_gain = max(abs(alpha_active), abs(beta_active)) .* ...
    sqrt(sum(abs(W_active).^2, 2));
positive_gain = neuron_gain > 0 & isfinite(neuron_gain);
neuron_scale_active = ones(d_active, 1);
if any(positive_gain)
    reference_gain = exp(mean(log(neuron_gain(positive_gain))));
    neuron_scale_active(positive_gain) = ...
        (reference_gain ./ neuron_gain(positive_gain)).^2;
end
if any(~isfinite(neuron_scale_active)) || ...
        any(neuron_scale_active <= 0)
    cand.failure_reason = 'invalid_terminal_neuron_scale';
    return
end
reduction.active_idx = active_idx;
reduction.fixed_idx = fixed_idx;
reduction.neuron_scale_active = neuron_scale_active;
active_selector = sparse(d, d_active);
active_selector(active_idx, :) = speye(d_active);
try
    safe_cvx_clear();
    if d_active > 0
        cvx_begin sdp quiet
            cvx_solver sdpt3
            variable lambda_solver_diag_active(d_active) nonnegative
            variable F_gain nonnegative
            if has_prefix_stage
                variable tau_prefix nonnegative
            else
                tau_prefix = 0;
            end

            Lambda_terminal_expr = active_selector * ...
                (stage_scale * diag(neuron_scale_active .* ...
                lambda_solver_diag_active)) * active_selector';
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

    lambda_scaled_diag = zeros(d, 1);
    if d_active > 0
        lambda_scaled_diag(active_mask) = stage_scale * ...
            neuron_scale_active .* ...
            full(double(lambda_solver_diag_active));
    end
    Lambda_scaled_raw = diag(lambda_scaled_diag);
    F_raw = full(double(F_gain));
    tau_prefix_raw = full(double(tau_prefix));
    cand = resnn_reconstruct_terminal_af( ...
        Gamma, Omega, M, has_prefix_stage, ...
        W, WN, A, B, alpha, beta, ...
        Lambda_scaled_raw, F_raw, tau_prefix_raw, ...
        'A', cvx_status, opts, reduction);
    cand.active_idx = active_idx;
    cand.fixed_idx = fixed_idx;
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
