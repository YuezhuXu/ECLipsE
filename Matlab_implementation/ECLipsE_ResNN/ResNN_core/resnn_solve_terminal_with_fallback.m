function selected = resnn_solve_terminal_with_fallback( ...
    Gamma, Omega, M, has_prefix_stage, W, WN, A, B, ...
    alpha, beta, requested, opts)
%RESNN_SOLVE_TERMINAL_WITH_FALLBACK Apply terminal candidate selection.

candA = resnn_empty_candidate();
candF = resnn_empty_candidate();
candC = resnn_empty_candidate();

if requested == 'A'
    candA = resnn_solve_terminal_acc( ...
        Gamma, Omega, M, has_prefix_stage, ...
        W, WN, A, B, alpha, beta, opts);
    if candA.valid
        selected = candA;
        selected.selection_reason = 'requested_variant_succeeded';
    else
        candF = resnn_solve_terminal_fast( ...
            Gamma, Omega, M, has_prefix_stage, ...
            W, WN, A, B, alpha, beta, opts);
        candC = resnn_solve_terminal_cf( ...
            Gamma, Omega, M, W, WN, A, B, alpha, beta, opts);
        if candF.valid && candC.valid
            if candF.F >= candC.F
                selected = candF;
                selected.selection_reason = 'acc_failed_smaller_terminal_Lip_fast';
            else
                selected = candC;
                selected.selection_reason = 'acc_failed_smaller_terminal_Lip_CF';
            end
        elseif candF.valid
            selected = candF;
            selected.selection_reason = 'acc_failed_only_fast_valid';
        elseif candC.valid
            selected = candC;
            selected.selection_reason = 'acc_failed_only_CF_valid';
        else
            selected = resnn_empty_candidate();
            selected.failure_reason = sprintf( ...
                'Acc: %s | Fast: %s | CF: %s', ...
                candA.failure_reason, candF.failure_reason, candC.failure_reason);
        end
    end
elseif requested == 'F'
    candF = resnn_solve_terminal_fast( ...
        Gamma, Omega, M, has_prefix_stage, ...
        W, WN, A, B, alpha, beta, opts);
    if candF.valid
        selected = candF;
        selected.selection_reason = 'requested_variant_succeeded';
    else
        candC = resnn_solve_terminal_cf( ...
            Gamma, Omega, M, W, WN, A, B, alpha, beta, opts);
        if candC.valid
            selected = candC;
            selected.selection_reason = 'fast_failed_CF_selected';
        else
            selected = resnn_empty_candidate();
            selected.failure_reason = sprintf( ...
                'Fast: %s | CF: %s', ...
                candF.failure_reason, candC.failure_reason);
        end
    end
else
    candC = resnn_solve_terminal_cf( ...
        Gamma, Omega, M, W, WN, A, B, alpha, beta, opts);
    selected = candC;
    if candC.valid
        selected.selection_reason = 'requested_CF';
    end
end

feasible_variants = {};
if candA.valid
    feasible_variants{end+1} = 'Acc';
end
if candF.valid
    feasible_variants{end+1} = 'Fast';
end
if candC.valid
    feasible_variants{end+1} = 'CF';
end
selected.fallback.feasible_variants = feasible_variants;
selected.fallback.candidate_metrics = [candA.Lip, candF.Lip, candC.Lip];
selected.fallback.selected_variant = selected.selected_variant;
selected.fallback.selection_reason = selected.selection_reason;
selected.fallback.failure_reasons.Acc = candA.failure_reason;
selected.fallback.failure_reasons.Fast = candF.failure_reason;
selected.fallback.failure_reasons.CF = candC.failure_reason;
selected.fallback.candidates.Acc = terminal_candidate_snapshot(candA);
selected.fallback.candidates.Fast = terminal_candidate_snapshot(candF);
selected.fallback.candidates.CF = terminal_candidate_snapshot(candC);
end

function snapshot = terminal_candidate_snapshot(cand)
%TERMINAL_CANDIDATE_SNAPSHOT Store compact terminal diagnostics.
snapshot.F = cand.F;
if isfield(cand, 'tau_prefix')
    snapshot.tau_prefix = cand.tau_prefix;
else
    snapshot.tau_prefix = cand.F;
end
snapshot.Lambda_scaled = cand.Lambda_scaled;
snapshot.valid = cand.valid;
end
