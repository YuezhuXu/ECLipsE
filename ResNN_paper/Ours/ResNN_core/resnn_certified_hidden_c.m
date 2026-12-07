function [c_cert, info] = resnn_certified_hidden_c(Mnext, Wnext)
%RESNN_CERTIFIED_HIDDEN_C Reconstruct the comparable hidden-stage score.

info.valid = false;
info.zero_geometry = false;
info.mu = NaN;
info.c_cert = NaN;
info.failure_detail = '';
G = Wnext' * Wnext;
G = 0.5 * (G + G');
if norm(G, 2) == 0
    c_cert = Inf;
    info.zero_geometry = true;
    info.valid = true;
    return
end

Mnext = 0.5 * (Mnext + Mnext');
Mnext_dagger = pinv(Mnext);
H = Wnext * Mnext_dagger * Wnext';
H = 0.5 * (H + H');
mu = max(real(eig(H)));
info.mu = mu;
if ~isfinite(mu) || mu <= 0
    c_cert = NaN;
    info.failure_detail = sprintf( ...
        'required mu to be finite and > 0; actual mu=%.16g', mu);
    return
end
c_cert = 1 / mu;
info.c_cert = c_cert;
info.valid = isfinite(c_cert) && c_cert > 0;
if ~info.valid
    info.failure_detail = sprintf( ...
        ['required c_i=1/mu to be finite and > 0; ' ...
         'actual c_i=%.16g, mu=%.16g'], c_cert, mu);
end
end
