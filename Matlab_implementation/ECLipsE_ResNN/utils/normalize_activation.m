function name = normalize_activation(activation)
%NORMALIZE_ACTIVATION Validate the activation name. Supported activations
%   are relu, leakyrelu (negative slope 0.01), elu, sigmoid, tanh, silu,
%   swish (the same function as silu), and softplus.

if ~(ischar(activation) || (isstring(activation) && isscalar(activation)))
    error('ResNNLip:InvalidActivation', ...
          'Activation must be a scalar string or character vector.');
end

name = lower(strtrim(char(activation)));
name = strrep(name, '-', '');
name = strrep(name, '_', '');
name = strrep(name, ' ', '');

supported = {'relu', 'leakyrelu', 'elu', 'sigmoid', 'tanh', ...
             'silu', 'swish', 'softplus'};
if ~any(strcmp(name, supported))
    error('ResNNLip:InvalidActivation', ...
          ['Unknown activation "%s". Supported activations are relu, ' ...
           'leakyrelu, elu, sigmoid, tanh, silu, swish, and softplus.'], ...
          char(activation));
end
end
