function [Gamma_next, Omega_next, info] = ...
    resnn_update_gamma_omega(Gamma, Omega, Xi, R, opts)
%RESNN_UPDATE_GAMMA_OMEGA Propagate Gamma and Omega.

info.valid = false;
info.failure_reason = '';
info.min_eig_Xi = NaN;

Xi = 0.5 * (Xi + Xi');
eig_Xi = real(eig(Xi));
min_eig_Xi = min(eig_Xi);
okXi = all(isfinite(eig_Xi)) && min_eig_Xi > 0;
info.min_eig_Xi = min_eig_Xi;
if ~okXi
    Gamma_next = [];
    Omega_next = [];
    info.failure_reason = 'Xi_not_strictly_pd';
    return
end

[Lx, flag] = chol(Xi, 'lower');
if flag ~= 0
    Gamma_next = [];
    Omega_next = [];
    info.failure_reason = 'Xi_factorization_failed';
    return
end

Xi_inv_Gamma = Lx' \ (Lx \ Gamma);
Gamma_next = R' * Xi_inv_Gamma;
Omega_next = Omega + Gamma' * Xi_inv_Gamma;
Omega_next = 0.5 * (Omega_next + Omega_next');

if any(~isfinite(Gamma_next(:))) || any(~isfinite(Omega_next(:)))
    Gamma_next = [];
    Omega_next = [];
    info.failure_reason = 'nonfinite_gamma_omega_update';
    return
end

info.valid = true;
end
