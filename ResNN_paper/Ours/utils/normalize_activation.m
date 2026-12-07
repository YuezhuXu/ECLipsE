function name = normalize_activation(activation)
%NORMALIZE_ACTIVATION Validate ELU and leaky-ReLU activation names.

if ~(ischar(activation) || (isstring(activation) && isscalar(activation)))
    error('ResNNLip:InvalidActivation', ...
          'Activation must be a scalar string or character vector.');
end

name = lower(strtrim(char(activation)));
name = strrep(name, '-', '_');
name = strrep(name, ' ', '_');

switch name
    case {'leakyrelu'}
        name = 'leakyrelu';
    case {'elu'}
        name = 'elu';
end
end
