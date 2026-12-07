function [alpha, beta] = resnn_silu_slope_bounds(a, b)
%RESNN_SILU_SLOPE_BOUNDS Bound the SiLU (swish) derivative over [a, b].
%   The derivative g(z) = s(z)(1 + z(1 - s(z))), with s the sigmoid, has
%   exactly two critical points, at -z_star and z_star, where
%   z_star*tanh(z_star/2) = 2. Its range over [a, b] is attained at a, b, or
%   these points. The extreme values at the critical points are widened by
%   1e-12 to absorb rounding. Infinite endpoints are allowed.

z_star = 2.399357280515468;
values = [silu_derivative(a), silu_derivative(b)];
if a <= -z_star && -z_star <= b
    values(end+1) = silu_derivative(-z_star) - 1e-12;
end
if a <= z_star && z_star <= b
    values(end+1) = silu_derivative(z_star) + 1e-12;
end
alpha = min(values);
beta = max(values);
end


function d = silu_derivative(z)
if z == -Inf
    d = 0;
elseif z == Inf
    d = 1;
else
    s = 1 / (1 + exp(-z));
    d = s * (1 + z * (1 - s));
end
end
