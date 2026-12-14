function y = apply_activation(activation, x)
%APPLY_ACTIVATION Evaluate the activation elementwise.

name = normalize_activation(activation);
switch name
    case 'relu'
        y = max(x, 0);
    case 'leakyrelu'
        y = max(x, 0.01 * x);
    case 'elu'
        y = x;
        idx = x < 0;
        y(idx) = expm1(x(idx));
    case 'sigmoid'
        y = 1 ./ (1 + exp(-x));
    case 'tanh'
        y = tanh(x);
    case {'silu', 'swish'}
        y = x ./ (1 + exp(-x));
    case 'softplus'
        y = log1p(exp(-abs(x))) + max(x, 0);
end

if any(~isfinite(y(:)))
    error('ResNNLip:NonfiniteActivation', ...
          'The nominal activation evaluation produced a nonfinite value.');
end
end
