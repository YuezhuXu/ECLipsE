function [alpha, beta] = resnn_activation_slope_range(activation, lo, hi)
%RESNN_ACTIVATION_SLOPE_RANGE Bound ELU or leaky-ReLU derivatives.

name = normalize_activation(activation);
lo = lo(:);
hi = hi(:);
if numel(lo) ~= numel(hi) || any(~isfinite(lo)) || any(~isfinite(hi)) || ...
        any(lo > hi)
    error('ResNNLip:InvalidActivationInterval', ...
          'Activation intervals must be finite and ordered.');
end

alpha = zeros(size(lo));
beta = zeros(size(lo));

for j = 1:numel(lo)
    a = lo(j);
    b = hi(j);
    switch name
        case 'leakyrelu'
            if b < 0
                alpha(j) = 0.01;
                beta(j) = 0.01;
            elseif a > 0
                alpha(j) = 1;
                beta(j) = 1;
            else
                alpha(j) = 0.01;
                beta(j) = 1;
            end
        case 'elu'
            if b < 0
                alpha(j) = exp(a);
                beta(j) = exp(b);
            elseif a > 0
                alpha(j) = 1;
                beta(j) = 1;
            else
                alpha(j) = exp(a);
                beta(j) = 1;
            end
    end
end

if any(~isfinite(alpha)) || any(~isfinite(beta)) || any(alpha > beta)
    error('ResNNLip:InvalidSlopeBounds', ...
          'Activation slope bounds are nonfinite or unordered.');
end
end
