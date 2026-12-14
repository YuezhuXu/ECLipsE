% TERMINAL_ISOLATION  Ours vs. EGL-match on the large-scale full-skip ResNNs
% (Appendix B.5). Plain script: press Run.
%
% Layers 1..N-2 are computed once by the proposed method (same multipliers,
% refined slope bounds, normalization, hidden margin, affine merging, and
% fallback) and shared by both estimates. Only layer N-1 onward differs.
%   Ours      : residual-aware terminal certificate (Theorem 1), with
%               fallback.
%   EGL-match : one ordinary stage SDP with W_next = W_N (same solver and
%               fallback), followed by the branch-separable terminal estimate
%               L = sigma_max(A) + sigma_max(B) sqrt(lambda_max(W_N M^+ W_N')).
% The study is run twice, with the interior margin at layer N-1 of both Ours
% and EGL-match set to its default value 1e-8 and to 0.
% Output (results/terminal_isolation/):
%   terminal_isolation.csv              terminal margin 1e-8
%   terminal_isolation_zero_margin.csv  terminal margin 0

clear; clc;
here = fileparts(mfilename('fullpath'));
sim_root = fileparts(here);
ours_dir = fullfile(sim_root, 'Ours');
addpath(ours_dir, fullfile(ours_dir, 'utils'), fullfile(ours_dir, 'ResNN_core'));

% Settings
exp_name     = 'random_full_leakyrelu';
act_name     = 'leakyrelu';
depth_list   = [20 30 40 50 60];
width_list   = [40 60 80 100];
deltaz_list  = [0.1, 1, 10];
variant_list = {'Fast', 'CF', 'Acc'};
zc0          = [-8.8; 12.7; -1.1; 20.3; 5.4];

terminal_margin_list = [1e-8, 0];
out_name_list = {'terminal_isolation.csv', ...
                 'terminal_isolation_zero_margin.csv'};

opts_hidden    = resnn_internal_options();   % layers 1..N-2

no_fb = {'AffineComposition', 'ExactAffine'};   % not counted as fallback

out_dir = fullfile(sim_root, 'results', 'terminal_isolation');
if ~exist(out_dir, 'dir'); mkdir(out_dir); end
act = normalize_activation(act_name);

for im = 1:numel(terminal_margin_list)
opts_terminal = resnn_internal_options();    % Ours, layer N-1
opts_terminal.tau_pd_opt_rel = terminal_margin_list(im);
opts_egl_match = resnn_internal_options();   % EGL-match, layer N-1
opts_egl_match.tau_pd_opt_rel = terminal_margin_list(im);
out_file = fullfile(out_dir, out_name_list{im});
rows = struct([]);
for dz = deltaz_list
for iv = 1:numel(variant_list)
variant = variant_list{iv};
vmode = resnn_normalize_variant(variant);
for net_depth = depth_list
for net_width = width_list
    ds = sprintf('lyr%02dn%02d_%s.mat', net_depth, net_width, act_name);
    data = load(fullfile(sim_root, 'datasets', exp_name, ds));
    weights = data.weights; biases = data.biases; A = data.A; B = data.B;
    N = numel(weights);
    L_ours = NaN; L_egl_match = NaN; fb_ours = NaN; fb_egl_match = NaN;
    shift_over_F = NaN; failure = '';
    safe_cvx_clear();
    try
        % Layers 1..N-2: one shared pass of the proposed method
        zc = zc0;
        M = eye(numel(zc)); Gamma = eye(numel(zc)); Omega = zeros(numel(zc));
        pending = []; all_affine = true; has_prefix = false; fb = 0;
        for i = 1:(N-1)
            v_center = weights{i} * zc + biases{i}(:);
            zc = apply_activation(act, v_center);
            W = weights{i};
            if ~isempty(pending); W = W * pending; end
            [lo, hi] = resnn_preactivation_interval(W, M, v_center, dz, opts_hidden);
            [alpha, beta] = resnn_activation_slope_range(act, lo, hi);
            layer_affine = all(abs(beta - alpha) < opts_hidden.tol_fixed);
            all_affine = all_affine && layer_affine;
            if i == N-1; break; end
            if layer_affine                       % affine-layer merging
                pending = diag(alpha) * W;
                continue
            end
            pending = [];
            cand = resnn_solve_hidden_with_fallback( ...
                M, W, weights{i+1}, alpha, beta, vmode, opts_hidden);
            if ~cand.valid
                error('hidden layer %d: %s', i, cand.failure_reason);
            end
            fb = fb + ~any(strcmp(cand.selected_variant, [{variant}, no_fb]));
            [Gamma, Omega, p] = resnn_update_gamma_omega( ...
                Gamma, Omega, cand.X, cand.R, opts_hidden);
            if ~p.valid
                error('Gamma/Omega update %d: %s', i, p.failure_reason);
            end
            has_prefix = true;
            M = cand.Mnext;
        end

        % Layer N-1: same state (M, Gamma, Omega, alpha, beta, W)
        WN = weights{N};
        if all_affine                             % locally affine network: exact
            L_ours = norm(A + B * WN * diag(alpha) * W, 2);
            L_egl_match = norm(A, 2) + norm(B, 2) * norm(WN * diag(alpha) * W, 2);
            fb_ours = fb; fb_egl_match = fb;
        else
            % Ours: residual-aware terminal certificate
            term = resnn_solve_terminal_with_fallback( ...
                Gamma, Omega, M, has_prefix, W, WN, A, B, alpha, beta, vmode, opts_terminal);
            if term.valid
                L_ours = term.Lip;
                fb_ours = fb + ~any(strcmp(term.selected_variant, [{variant}, no_fb]));
                if ~isempty(term.Psi)             % terminal margin / F (Acc, Fast)
                    shift_over_F = opts_terminal.tau_pd_opt_rel * ...
                        trace(term.Psi) / size(term.Psi, 1) / term.F;
                end
            else
                failure = ['Ours terminal: ' term.failure_reason];
            end
            % EGL-match: stage SDP at layer N-1 and EGL terminal estimate
            if layer_affine                       % EGL merges an affine last layer
                WM = WN * diag(alpha) * W; Mlast = M; fb_egl_match = fb;
            else
                cand_egl = resnn_solve_hidden_with_fallback( ...
                    M, W, WN, alpha, beta, vmode, opts_egl_match);
                if cand_egl.valid
                    WM = WN; Mlast = cand_egl.Mnext;
                    fb_egl_match = fb + ~any(strcmp(cand_egl.selected_variant, [{variant}, no_fb]));
                else
                    WM = []; failure = [failure ' | EGL-match: ' cand_egl.failure_reason];
                end
            end
            if ~isempty(WM)
                H = WM * pinv(0.5 * (Mlast + Mlast')) * WM';
                L_egl_match = norm(A, 2) + norm(B, 2) * sqrt(max(real(eig(0.5 * (H + H')))));
            end
        end
    catch ME
        failure = [failure ' | ' ME.message];
    end
    safe_cvx_clear();

    r = struct('depth', net_depth, 'width', net_width, ...
        'deltaz', dz, 'variant', variant, ...
        'L_ours', L_ours, 'L_EGL_match', L_egl_match, ...
        'EGL_match_over_ours', L_egl_match / L_ours, ...
        'fallbacks_ours', fb_ours, 'fallbacks_EGL_match', fb_egl_match, ...
        'terminal_shift_over_F', shift_over_F, ...
        'failure', strrep(failure, ',', ';'));
    rows = [rows, r];
    writetable(struct2table(rows, 'AsArray', true), out_file);
    fprintf('%s dz=%g %-4s: Ours = %.6g | EGL-match = %.6g\n', ...
        ds, dz, variant, L_ours, L_egl_match);
end
end
end
end
fprintf('Saved %s\n', out_file);
end
