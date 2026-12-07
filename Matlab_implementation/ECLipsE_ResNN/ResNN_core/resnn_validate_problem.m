function resnn_validate_problem(weights, biases, A, B, zc, deltaz, activation, variant)
%RESNN_VALIDATE_PROBLEM Validate dimensions and finite-valued input data.

if ~iscell(weights) || isempty(weights)
    error('ResNNLip:InvalidWeights', ...
          'weights must be a nonempty cell array of real matrices.');
end
if ~iscell(biases) || numel(biases) ~= numel(weights)
    error('ResNNLip:InvalidBiases', ...
          'biases must be a cell array with one entry per weight matrix.');
end
if ~isvector(zc) || ~isreal(zc) || any(~isfinite(zc(:)))
    error('ResNNLip:InvalidCenter', ...
          'zc must be a finite real vector.');
end
if ~isscalar(deltaz) || ~isreal(deltaz) || ~isfinite(deltaz) || deltaz < 0
    error('ResNNLip:InvalidRadius', ...
          'deltaz must be a finite nonnegative real scalar.');
end

normalize_activation(activation);
resnn_normalize_variant(variant);

d0 = numel(zc);
N = numel(weights);
previous_width = d0;

for i = 1:N
    Wi = weights{i};
    bi = biases{i};
    if ~ismatrix(Wi) || ~isreal(Wi) || isempty(Wi) || any(~isfinite(Wi(:)))
        error('ResNNLip:InvalidWeightMatrix', ...
              'weights{%d} must be a nonempty finite real matrix.', i);
    end
    if size(Wi, 2) ~= previous_width
        error('ResNNLip:DimensionMismatch', ...
              'weights{%d} has an incompatible input dimension.', i);
    end
    if ~isvector(bi) || ~isreal(bi) || numel(bi) ~= size(Wi, 1) || ...
            any(~isfinite(bi(:)))
        error('ResNNLip:InvalidBiasVector', ...
              'biases{%d} must have one finite real entry per output row.', i);
    end
    previous_width = size(Wi, 1);
end

dN = size(weights{N}, 1);
if ~ismatrix(A) || ~isreal(A) || ~isequal(size(A), [dN, d0]) || ...
        any(~isfinite(A(:)))
    error('ResNNLip:InvalidA', ...
          'A must be a finite real dN-by-d0 matrix.');
end
if ~ismatrix(B) || ~isreal(B) || ~isequal(size(B), [dN, dN]) || ...
        any(~isfinite(B(:)))
    error('ResNNLip:InvalidB', ...
          'B must be a finite real dN-by-dN matrix.');
end
end
