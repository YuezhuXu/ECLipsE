function selected = resnn_solve_hidden_with_fallback( ...
    M, W, Wnext, alpha, beta, requested, opts)
%RESNN_SOLVE_HIDDEN_WITH_FALLBACK Apply the specified hidden-stage policy.

candA = resnn_empty_candidate();
candF = resnn_empty_candidate();
candC = resnn_empty_candidate();

if requested == 'A'
    candA = resnn_solve_hidden_acc(M, W, Wnext, alpha, beta, opts);
    if candA.valid
        selected = candA;
        selected.selection_reason = 'requested_variant_succeeded';
    else
        candF = resnn_solve_hidden_fast(M, W, Wnext, alpha, beta, opts);
        candC = resnn_solve_hidden_cf(M, W, Wnext, alpha, beta, opts);
        if candF.valid && candC.valid
            if candF.c >= candC.c
                selected = candF;
                selected.selection_reason = 'acc_failed_larger_hidden_c_fast';
            else
                selected = candC;
                selected.selection_reason = 'acc_failed_larger_hidden_c_CF';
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
    candF = resnn_solve_hidden_fast(M, W, Wnext, alpha, beta, opts);
    if candF.valid
        selected = candF;
        selected.selection_reason = 'requested_variant_succeeded';
    else
        candC = resnn_solve_hidden_cf(M, W, Wnext, alpha, beta, opts);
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
    candC = resnn_solve_hidden_cf(M, W, Wnext, alpha, beta, opts);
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
selected.fallback.candidate_metrics = [candA.c, candF.c, candC.c];
selected.fallback.selected_variant = selected.selected_variant;
selected.fallback.selection_reason = selected.selection_reason;
selected.fallback.failure_reasons.Acc = candA.failure_reason;
selected.fallback.failure_reasons.Fast = candF.failure_reason;
selected.fallback.failure_reasons.CF = candC.failure_reason;
end
