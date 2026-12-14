function mode = resnn_normalize_variant(variant)
%RESNN_NORMALIZE_VARIANT Convert a public variant name to its marker.

if ~(ischar(variant) || (isstring(variant) && isscalar(variant)))
    error('ResNNLip:InvalidVariant', ...
          'Variant must be Acc, Fast, or CF.');
end

name = lower(strtrim(char(variant)));
switch name
    case 'acc'
        mode = 'A';
    case 'fast'
        mode = 'F';
    case 'cf'
        mode = 'C';
    otherwise
        error('ResNNLip:InvalidVariant', ...
              'Variant must be Acc, Fast, or CF.');
end
end
