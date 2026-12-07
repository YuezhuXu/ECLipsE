function Psi = resnn_assemble_terminal( ...
    Gamma, Omega, M, has_prefix_stage, W, WN, A, B, ...
    alpha, beta, Lambda_terminal, F_gain, tau_prefix, reduction)
%RESNN_ASSEMBLE_TERMINAL Form the compact terminal certificate.

if nargin < 14
    reduction = struct();
end
d = size(W, 1);
if isfield(reduction, 'active_idx')
    active_idx = reduction.active_idx;
    fixed_idx = reduction.fixed_idx;
else
    active_idx = (1:d)';
    fixed_idx = zeros(0, 1);
end

W_active = W(active_idx, :);
Da = diag(alpha(active_idx));
Db = diag(beta(active_idx));
Ds = diag(alpha(active_idx) + beta(active_idx));
Lambda_active = Lambda_terminal(active_idx, active_idx);
U = W_active' * Da * Lambda_active * Db * W_active;
U = 0.5 * (U + U');
R = 0.5 * W_active' * Ds * Lambda_active;
C = B * WN;
C_active = C(:, active_idx);
if isempty(fixed_idx)
    C_fixed = zeros(size(A, 1), size(W, 2));
else
    C_fixed = C(:, fixed_idx) * ...
        diag(alpha(fixed_idx)) * W(fixed_idx, :);
end

d0 = size(A, 2);
dy = size(A, 1);
d_active = numel(active_idx);
if has_prefix_stage
    Omega_sym = 0.5 * (Omega + Omega');
    [L_omega, flag_omega] = chol(Omega_sym, 'lower');
    if flag_omega ~= 0
        error('ResNNLip:TerminalOmegaNotPD', ...
              'The terminal prefix Omega matrix must be positive definite.');
    end
    H00 = L_omega' \ (L_omega \ eye(size(Omega_sym)));
    Z = L_omega' \ (L_omega \ Gamma');
    H0h = -Z;
    Hhh = 0.5 * (M + M') + Gamma * Z;
    H00 = 0.5 * (H00 + H00');
    Hhh = 0.5 * (Hhh + Hhh');
    P00 = (F_gain - tau_prefix) * eye(d0) + tau_prefix * H00;
    P0h = tau_prefix * H0h;
    Phh = tau_prefix * Hhh;
    if d_active > 0
        Psi = [eye(dy), F_gain*A, F_gain*C_fixed, F_gain*C_active; ...
               F_gain*A', P00, P0h, zeros(d0, d_active); ...
               F_gain*C_fixed', P0h', Phh+U, -R; ...
               F_gain*C_active', zeros(d_active, d0), ...
               -R', Lambda_active];
    else
        Psi = [eye(dy), F_gain*A, F_gain*C_fixed; ...
               F_gain*A', P00, P0h; ...
               F_gain*C_fixed', P0h', Phh];
    end
else
    A_effective = A + C_fixed;
    if d_active > 0
        Psi = [eye(dy), F_gain*A_effective, F_gain*C_active; ...
               F_gain*A_effective', F_gain*eye(d0)+U, -R; ...
               F_gain*C_active', -R', Lambda_active];
    else
        Psi = [eye(dy), F_gain*A_effective; ...
               F_gain*A_effective', F_gain*eye(d0)];
    end
end
Psi = 0.5 * (Psi + Psi');
end
