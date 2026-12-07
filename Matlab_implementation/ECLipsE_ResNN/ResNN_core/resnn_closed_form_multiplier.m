function [Lambda, alpha_used, beta_used, T] = resnn_closed_form_multiplier(M_base, W, alpha, beta, opts)
%RESNN_CLOSED_FORM_MULTIPLIER Build the scalar CF multiplier.

if any(alpha .* beta < 0)
    error('ResNNLip:CFInapplicable', ...
          ['CF variant requires alpha_j*beta_j >= 0 for every hidden ' ...
           'neuron and is not valid for the given neural network. ' ...
           'Please try another variant.']);
end

alpha_used = alpha(:);
beta_used = beta(:);
for j = 1:numel(alpha_used)
    if alpha_used(j) >= 0
        alpha_used(j) = 0;
    elseif beta_used(j) <= 0
        beta_used(j) = 0;
    end
end

M_base = 0.5 * (M_base + M_base');
[L, flag] = chol(M_base, 'lower');
if flag ~= 0
    error('ResNNLip:CFBaseMetricNotPD', ...
          'The CF base metric must be strictly positive definite.');
end
Y = L' \ (L \ W');
Ds = diag(alpha_used + beta_used);
T = Ds * W * Y * Ds;
T = 0.5 * (T + T');
if any(~isfinite(T(:)))
    error('ResNNLip:CFMultiplierFailed', ...
          'The CF multiplier matrix is nonfinite.');
end
mu = max(real(eig(T)));
if mu > 0
    lambda_raw = 2 / mu;
else
    lambda_raw = 1;
end
lambda = min(opts.lambda_cap, lambda_raw);
if ~isfinite(lambda) || lambda <= 0
    error('ResNNLip:CFMultiplierFailed', ...
          'The theoretical CF multiplier is nonfinite or nonpositive.');
end
Lambda = lambda * eye(size(W, 1));
end
