function [alpha, beta] = resnn_global_slope_range(activation)
%RESNN_GLOBAL_SLOPE_RANGE Slope bounds of the activation over all inputs.

name = normalize_activation(activation);
switch name
    case 'relu'
        alpha = 0;
        beta = 1;
    case 'leakyrelu'
        alpha = 0.01;
        beta = 1;
    case 'elu'
        alpha = 0;
        beta = 1;
    case 'sigmoid'
        alpha = 0;
        beta = 0.25;
    case 'tanh'
        alpha = 0;
        beta = 1;
    case 'softplus'
        alpha = 0;
        beta = 1;
    case {'silu', 'swish'}
        [alpha, beta] = resnn_silu_slope_bounds(-Inf, Inf);
end
end
