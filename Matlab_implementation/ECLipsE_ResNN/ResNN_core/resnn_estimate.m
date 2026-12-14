function [Lip, info] = resnn_estimate( ...
    weights, biases, A, B, zc, deltaz, activation, variant, slope_mode, label)
%RESNN_ESTIMATE Residual-aware l2 Lipschitz estimation shared by the local
%   and global estimators. The same activation is used at every hidden
%   layer, and the final network layer is affine. With slope_mode 'local',
%   the slope bounds of each hidden layer are refined over the input ball
%   B(zc, deltaz). With slope_mode 'global', the global slope bounds of the
%   activation are used at every hidden layer, and zc, deltaz, and the
%   biases are not used.

opts = resnn_internal_options();
resnn_validate_problem( ...
    weights, biases, A, B, zc, deltaz, activation, variant);
mode = resnn_normalize_variant(variant);
activation = normalize_activation(activation);
zc = zc(:);
N = numel(weights);
is_global = strcmp(slope_mode, 'global');
if is_global
    [global_alpha, global_beta] = resnn_global_slope_range(activation);
end

info.status = 'running';
info.valid = false;
info.requested_variant = resnn_mode_name(mode);
info.selected_terminal_variant = '';
info.selected_terminal_path = '';
info.Lip = NaN;
info.slope_mode = slope_mode;
if is_global
    info.input_center = [];
    info.input_radius = Inf;
else
    info.input_center = zc;
    info.input_radius = deltaz;
end
info.activation = activation;
info.stage_history = cell(max(N-1, 0), 1);
info.terminal = struct();
info.options = opts;
info.failure_stage = [];
info.failure_reason = '';
info.has_prefix_stage = false;

if N == 1
    J = A + B * weights{1};
    Lip = norm(J, 2);
    info.status = 'success_affine_network';
    info.valid = true;
    info.selected_terminal_variant = 'ExactAffine';
    info.selected_terminal_path = 'ExactAffine';
    info.Lip = Lip;
    info.terminal.Lip = Lip;
    info.terminal.J = J;
    return
end

d0 = numel(zc);
M = eye(d0);
zc_current = zc;
Gamma = eye(d0);
Omega = zeros(d0);
pending_linear = [];
all_layers_affine_so_far = true;
terminal = resnn_empty_candidate();
has_prefix_stage = false;

for i = 1:(N-1)
    fprintf('%s %s stage %d of %d.\n', label, resnn_mode_name(mode), i, N-1);
    W_original = weights{i};
    try
        if isempty(pending_linear)
            W_eff = W_original;
        else
            W_eff = W_original * pending_linear;
        end
        if is_global
            d_i = size(W_original, 1);
            v_center = NaN(d_i, 1);
            zc_next = [];
            pre_low = -Inf(d_i, 1);
            pre_high = Inf(d_i, 1);
            interval_info = struct('q', [], 'radius', Inf(d_i, 1), ...
                                   'min_eig_M', []);
            alpha = global_alpha * ones(d_i, 1);
            beta = global_beta * ones(d_i, 1);
        else
            b_original = biases{i}(:);
            v_center = W_original * zc_current + b_original;
            zc_next = apply_activation(activation, v_center);
            [pre_low, pre_high, interval_info] = ...
                resnn_preactivation_interval( ...
                    W_eff, M, v_center, deltaz, opts);
            [alpha, beta] = resnn_activation_slope_range( ...
                activation, pre_low, pre_high);
        end
    catch ME
        [Lip, info] = resnn_mark_failure(info, i, ME.message);
        return
    end

    current_layer_affine = all(abs(beta - alpha) < opts.tol_fixed);
    all_layers_affine_so_far = ...
        all_layers_affine_so_far && current_layer_affine;
    if i < N-1 && current_layer_affine
        pending_linear = diag(alpha) * W_eff;
        affine_candidate = resnn_empty_candidate();
        affine_candidate.valid = true;
        affine_candidate.manual_certificate_ok = true;
        affine_candidate.mode = 'AffineComposition';
        affine_candidate.selected_variant = 'AffineComposition';
        affine_candidate.selection_reason = 'complete_fixed_slope_layer';
        affine_candidate.alpha = alpha;
        affine_candidate.beta = beta;
        affine_candidate.Mnext = M;
        affine_candidate.cvx_status = 'not_run_affine_composition';
        info.stage_history{i} = resnn_stage_record( ...
            i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
            mode, M, affine_candidate, Gamma, Omega, opts);
        info.stage_history{i}.interval = interval_info;
        zc_current = zc_next;
        continue
    end

    if i == N-1 && all_layers_affine_so_far
        J_exact = A + B * weights{N} * diag(alpha) * W_eff;
        Lip = norm(J_exact, 2);

        terminal = resnn_empty_candidate();
        terminal.valid = true;
        terminal.manual_certificate_ok = true;
        terminal.mode = 'ExactAffine';
        terminal.selected_variant = 'ExactAffine';
        if N == 2
            terminal.selected_terminal_path = 'N2-ExactAffine';
        else
            terminal.selected_terminal_path = 'ExactAffine';
        end
        terminal.selection_reason = 'locally_affine_network';
        terminal.alpha = alpha;
        terminal.beta = beta;
        terminal.Mnext = M;
        terminal.cvx_status = 'not_run_exact_affine';
        terminal.Lip = Lip;
        terminal.J = J_exact;
        if N == 2
            terminal.tau_prefix = 0;
        end

        info.stage_history{i} = resnn_stage_record( ...
            i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
            mode, M, terminal, Gamma, Omega, opts);
        info.stage_history{i}.interval = interval_info;
        info.stage_history{i}.J_exact = J_exact;
        info.stage_history{i}.Lip = Lip;
        zc_current = zc_next;
        continue
    end

    pending_linear = [];
    M_before = M;
    if i < N-1
        Wnext = weights{i+1};
        candidate = resnn_solve_hidden_with_fallback( ...
            M, W_eff, Wnext, alpha, beta, mode, opts);
        if ~candidate.valid
            [Lip, info] = resnn_mark_failure( ...
                info, i, candidate.failure_reason);
            info.stage_history{i} = resnn_stage_record( ...
                i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
                mode, M_before, candidate, Gamma, Omega, opts);
            return
        end

        [Gamma_new, Omega_new, propagation_info] = ...
            resnn_update_gamma_omega( ...
                Gamma, Omega, candidate.X, candidate.R, opts);
        if ~propagation_info.valid
            [Lip, info] = resnn_mark_failure( ...
                info, i, propagation_info.failure_reason);
            info.stage_history{i} = resnn_stage_record( ...
                i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
                mode, M_before, candidate, Gamma, Omega, opts);
            info.stage_history{i}.propagation_info = propagation_info;
            return
        end

        Gamma = Gamma_new;
        Omega = Omega_new;
        has_prefix_stage = true;
        info.has_prefix_stage = true;
        M = candidate.Mnext;
        info.stage_history{i} = resnn_stage_record( ...
            i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
            mode, M_before, candidate, Gamma, Omega, opts);
        info.stage_history{i}.interval = interval_info;
        info.stage_history{i}.propagation_info = propagation_info;
    else
        terminal = resnn_solve_terminal_with_fallback( ...
            Gamma, Omega, M, has_prefix_stage, W_eff, weights{N}, ...
            A, B, alpha, beta, mode, opts);
        if N == 2
            terminal.tau_prefix = 0;
            terminal.selected_terminal_path = ...
                ['N2-' terminal.selected_variant];
        else
            terminal.selected_terminal_path = terminal.selected_variant;
        end
        info.stage_history{i} = resnn_stage_record( ...
            i, W_eff, v_center, pre_low, pre_high, alpha, beta, ...
            mode, M_before, terminal, Gamma, Omega, opts);
        info.stage_history{i}.interval = interval_info;
        if ~terminal.valid
            [Lip, info] = resnn_mark_failure( ...
                info, i, terminal.failure_reason);
            info.terminal = terminal;
            return
        end
        Lip = terminal.Lip;
    end
    zc_current = zc_next;
end

info.status = 'success';
info.valid = true;
info.selected_terminal_variant = terminal.selected_variant;
info.selected_terminal_path = terminal.selected_terminal_path;
info.Lip = Lip;
info.terminal = terminal;
end
