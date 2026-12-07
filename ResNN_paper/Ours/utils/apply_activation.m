function y = apply_activation(activation, x)
%APPLY_ACTIVATION Evaluate ELU or leaky-ReLU elementwise.

name = normalize_activation(activation);
switch name
    case 'leakyrelu'
        y = max(x, 0.01 * x);
    case 'elu'
        y = x;
        idx = x < 0;
        y(idx) = expm1(x(idx));
end

if any(~isfinite(y(:)))
    error('ResNNLip:NonfiniteActivation', ...
          'The nominal activation evaluation produced a nonfinite value.');
end
end
