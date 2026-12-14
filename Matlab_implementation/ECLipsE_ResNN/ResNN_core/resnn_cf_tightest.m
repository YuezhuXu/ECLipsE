function [Lip, info] = resnn_cf_tightest( ...
    Lip, info, weights, biases, A, B, zc, deltaz, activation, slope_mode, label)
%RESNN_CF_TIGHTEST For the CF variant, return the smallest of three
%   certified bounds: the residual-aware closed-form bound, the
%   branch-separable closed-form bound ||A|| + L(B*f), and the trivial
%   product-of-norms bound. The residual-aware closed-form bound fixes
%   eta = 1 and can be looser than the other two when the nonlinear branch
%   is strongly contractive.

if ~strcmp(info.requested_variant, 'CF') || ~info.valid
    return
end

[L_branch, info_branch] = resnn_estimate(weights, biases, zeros(size(A)), ...
    B, zc, deltaz, activation, 'CF', slope_mode, [label ' branch']);
if info_branch.valid
    L_separable = norm(A, 2) + L_branch;
else
    L_separable = Inf;
end

[alpha_global, beta_global] = resnn_global_slope_range(activation);
slope_bound = max(abs(alpha_global), abs(beta_global));
L_trivial = norm(A, 2) + norm(B, 2) * norm(weights{end}, 2) * ...
    prod(cellfun(@(W) norm(W, 2), weights(1:end-1))) * ...
    slope_bound ^ (numel(weights) - 1);

names = {'residual', 'branch_separable', 'trivial'};
bounds = [Lip, L_separable, L_trivial];
[Lip, k] = min(bounds);

info.cf_bounds = cell2struct(num2cell(bounds), names, 2);
info.cf_selected_bound = names{k};
info.Lip = Lip;
end
