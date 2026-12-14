function [alpha, beta] = resnn_activation_slope_range(activation, lo, hi)
%RESNN_ACTIVATION_SLOPE_RANGE Bound the activation derivative over each
%   preactivation interval [lo(j), hi(j)].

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
        case 'relu'
            if b < 0
                alpha(j) = 0;
                beta(j) = 0;
            elseif a > 0
                alpha(j) = 1;
                beta(j) = 1;
            else
                alpha(j) = 0;
                beta(j) = 1;
            end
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
        case 'sigmoid'
            % The derivative s(1-s) is largest at 0 and decreases in |z|.
            da = sigmoid_derivative(a);
            db = sigmoid_derivative(b);
            alpha(j) = min(da, db);
            if a <= 0 && b >= 0
                beta(j) = 0.25;
            else
                beta(j) = max(da, db);
            end
        case 'tanh'
            % The derivative 1-tanh^2 is largest at 0 and decreases in |z|.
            da = 1 - tanh(a)^2;
            db = 1 - tanh(b)^2;
            alpha(j) = min(da, db);
            if a <= 0 && b >= 0
                beta(j) = 1;
            else
                beta(j) = max(da, db);
            end
        case 'softplus'
            % The derivative is the sigmoid, which is increasing.
            alpha(j) = 1 / (1 + exp(-a));
            beta(j) = 1 / (1 + exp(-b));
        case {'silu', 'swish'}
            [alpha(j), beta(j)] = resnn_silu_slope_bounds(a, b);
    end
end

if any(~isfinite(alpha)) || any(~isfinite(beta)) || any(alpha > beta)
    error('ResNNLip:InvalidSlopeBounds', ...
          'Activation slope bounds are nonfinite or unordered.');
end
end


function d = sigmoid_derivative(z)
s = 1 / (1 + exp(-z));
d = s * (1 - s);
end
