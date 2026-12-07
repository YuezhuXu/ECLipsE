function name = resnn_mode_name(mode)
%RESNN_MODE_NAME Convert an internal marker to a public name.

switch mode
    case 'A'
        name = 'Acc';
    case 'F'
        name = 'Fast';
    case 'C'
        name = 'CF';
    otherwise
        name = char(mode);
end
end
