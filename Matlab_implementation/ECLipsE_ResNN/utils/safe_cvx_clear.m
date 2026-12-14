function safe_cvx_clear()
%SAFE_CVX_CLEAR Clear an unfinished CVX model without masking an error.

if exist('cvx_clear', 'file') == 0
    return
end
try
    cvx_clear
catch
end
end
