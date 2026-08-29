"""
Find good Lambda matrices for ECLipsE-Gen-Local algorithm
"""
import torch
import numpy as np
import cvxpy as cp


def _symmetrize(mat):
    return 0.5 * (mat + mat.T)


def _min_eig_sym(mat):
    return float(np.min(np.linalg.eigvalsh(_symmetrize(mat))).real)


def _max_eig_sym(mat):
    return float(np.max(np.linalg.eigvalsh(_symmetrize(mat))).real)


def _all_finite(mat):
    return np.all(np.isfinite(mat))


def find_good_lambdas(Wi, Winext, Miprev, alphai, betai, algo, optimization_margin=1e-8):
    """
    Find optimal Lambda matrix for a layer using specified algorithm.
    
    Args:
        Wi: Weight matrix of current layer (di x diprev)
        Winext: Weight matrix of next layer (dinext x di)
        Miprev: M matrix from previous layer (diprev x diprev)
        alphai: Lower slope bounds for each neuron (di,)
        betai: Upper slope bounds for each neuron (di,)
        algo: Algorithm to use ('Acc', 'Fast', or 'CF')
        optimization_margin: Relative SDP strict-feasibility margin (default: 1e-8)
    
    Returns:
        tuple: (Lambdai, ci, status, Xiprev, Mi)
            - Lambdai: Lambda matrix (di x di)
            - ci: Optimization objective value
            - status: 'Solved', 'Failed', or 'Skip'
            - Xiprev: X_i-1 matrix
            - Mi: M_i matrix
    """
    # Convert to appropriate types
    if isinstance(Wi, torch.Tensor):
        Wi = Wi.detach().cpu().numpy()
    if isinstance(Winext, torch.Tensor):
        Winext = Winext.detach().cpu().numpy()
    if isinstance(Miprev, torch.Tensor):
        Miprev = Miprev.detach().cpu().numpy()
    if isinstance(alphai, torch.Tensor):
        alphai = alphai.detach().cpu().numpy()
    if isinstance(betai, torch.Tensor):
        betai = betai.detach().cpu().numpy()
    
    Wi = np.asarray(Wi, dtype=np.float64)
    Winext = np.asarray(Winext, dtype=np.float64)
    Miprev = np.asarray(Miprev, dtype=np.float64)
    alphai = np.asarray(alphai, dtype=np.float64).flatten()
    betai = np.asarray(betai, dtype=np.float64).flatten()

    if optimization_margin < 0:
        raise ValueError("optimization_margin must be nonnegative")
    
    diprev = Wi.shape[1]
    di = Wi.shape[0]
    
    Dalphai = np.diag(alphai)
    Dbetai = np.diag(betai)
    
    # Find active neurons (those with beta_i != alpha_i)
    active_idx = np.where(np.abs(betai - alphai) >= 1e-20)[0]
    fix_idx = np.where(np.abs(betai - alphai) < 1e-20)[0]
    di_active = len(active_idx)
    
    # If all neurons are affine (no active neurons), skip
    if len(active_idx) == 0:
        Lambdai = np.zeros((di, di))
        ci = 0
        status = 'Skip'
        Xiprev = Miprev.copy()
        Mi = Miprev.copy()
        return Lambdai, ci, status, Xiprev, Mi
    
    if algo == 'Acc':
        # Accurate algorithm: optimize each Lambda_i entry independently
        
        # Restrict matrices to active indices
        Wi_active = Wi[active_idx, :]
        Winext_active = Winext[:, active_idx]
        Dalphai_active = Dalphai[np.ix_(active_idx, active_idx)]
        Dbetai_active = Dbetai[np.ix_(active_idx, active_idx)]
        
        # Define CVX problem
        ci = cp.Variable()
        Li_gen_active = cp.Variable(di_active, nonneg=True)
        Lambdai_active = cp.diag(Li_gen_active)
        
        # Construct K and target matrices (Schur form)
        top_left = Lambdai_active
        top_right = 0.5 * Lambdai_active @ (Dalphai_active + Dbetai_active) @ Wi_active
        bottom_left = 0.5 * Wi_active.T @ (Dalphai_active + Dbetai_active) @ Lambdai_active
        bottom_right = Miprev + Wi_active.T @ Dalphai_active @ Lambdai_active @ Dbetai_active @ Wi_active

        K = cp.bmat([
            [top_left, top_right],
            [bottom_left, bottom_right]
        ])

        Target = np.block([
            [Winext_active.T @ Winext_active, np.zeros((di_active, diprev))],
            [np.zeros((diprev, di_active)), np.zeros((diprev, diprev))]
        ])

        Schur_X = K - ci * Target
        margin = optimization_margin * cp.trace(K) / K.shape[0] * np.eye(K.shape[0])
        LMI = Schur_X - margin
        LMI = 0.5 * (LMI + cp.transpose(LMI))
        
        constraints = [
            LMI >> 0,
            ci >= 0,
            Li_gen_active >= 0
        ]
        
        problem = cp.Problem(cp.Minimize(-ci), constraints)
        
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=2500, eps=1e-6)
        except:
            status = 'Failed'
            return np.eye(di), 0, status, None, None
        
        # Extract results
        Li_gen = np.zeros(di)
        if Li_gen_active.value is not None:
            Li_gen[active_idx] = Li_gen_active.value
            mean_active = np.mean(Li_gen_active.value)
            Li_gen[fix_idx] = 1e2 * mean_active
        else:
            status = 'Failed'
            return np.eye(di), 0, status, None, None
        
        Lambdai = np.diag(Li_gen)
        ci_value = float(np.real(ci.value)) if ci.value is not None else 0.0

        # Compute Schur_X test matrix with actual values
        Li_active = Li_gen[active_idx]
        Lambdai_active_val = np.diag(Li_active)
        K_test = np.block([
            [
                Lambdai_active_val,
                0.5 * Lambdai_active_val @ (Dalphai_active + Dbetai_active) @ Wi_active,
            ],
            [
                0.5 * Wi_active.T @ (Dalphai_active + Dbetai_active) @ Lambdai_active_val,
                Miprev + Wi_active.T @ Dalphai_active @ Lambdai_active_val @ Dbetai_active @ Wi_active,
            ],
        ])
        Schur_X_test = _symmetrize(K_test - ci_value * Target)

        # Compute Xiprev and Mi
        Xiprev = Miprev + Wi.T @ Dalphai @ Lambdai @ Dbetai @ Wi
        Xiprev = _symmetrize(Xiprev)
        
        Mi = Lambdai - 0.25 * Lambdai @ np.diag(alphai + betai) @ Wi @ np.linalg.pinv(Xiprev) @ Wi.T @ np.diag(alphai + betai) @ Lambdai
        Mi = _symmetrize(Mi)

        # Check solution quality
        Schur_eig_min = _min_eig_sym(Schur_X_test)
        Xiprev_eig_min = _min_eig_sym(Xiprev)
        Mi_eig_min = _min_eig_sym(Mi)
        schur_ok = _all_finite(Schur_X_test) and (Schur_eig_min > 0)

        if ('Solved' in str(problem.status)) and schur_ok and \
                _all_finite(Li_gen) and np.isfinite(ci_value) and (ci_value >= 1e-12) and np.all(Li_gen >= 0) and \
                _all_finite(Xiprev) and (Xiprev_eig_min > 0) and \
                _all_finite(Mi) and (Mi_eig_min > 0):
            status = 'Solved'
        else:
            status = 'Failed'
        
    elif algo == 'Fast':
        # Fast algorithm: use scalar lambda for all active neurons
        
        # Restrict matrices to active indices
        Wi_active = Wi[active_idx, :]
        Winext_active = Winext[:, active_idx]
        Dalphai_active = Dalphai[np.ix_(active_idx, active_idx)]
        Dbetai_active = Dbetai[np.ix_(active_idx, active_idx)]
        
        # Define CVX problem
        ci = cp.Variable()
        li_gen_active = cp.Variable(nonneg=True)
        Lambdai_active = li_gen_active * np.eye(di_active)
        
        # Construct K and target matrices (Schur form)
        top_left = Lambdai_active
        top_right = 0.5 * Lambdai_active @ (Dalphai_active + Dbetai_active) @ Wi_active
        bottom_left = 0.5 * Wi_active.T @ (Dalphai_active + Dbetai_active) @ Lambdai_active
        bottom_right = Miprev + Wi_active.T @ Dalphai_active @ Lambdai_active @ Dbetai_active @ Wi_active

        K = cp.bmat([
            [top_left, top_right],
            [bottom_left, bottom_right]
        ])

        Target = np.block([
            [Winext_active.T @ Winext_active, np.zeros((di_active, diprev))],
            [np.zeros((diprev, di_active)), np.zeros((diprev, diprev))]
        ])

        Schur_X = K - ci * Target
        margin = optimization_margin * cp.trace(K) / K.shape[0] * np.eye(K.shape[0])
        LMI = Schur_X - margin
        LMI = 0.5 * (LMI + cp.transpose(LMI))
        
        constraints = [
            LMI >> 0,
            ci >= 0,
            li_gen_active >= 0
        ]
        
        problem = cp.Problem(cp.Minimize(-ci), constraints)
        
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=2500, eps=1e-6)
        except:
            status = 'Failed'
            return np.eye(di), 0, status, None, None
        
        # Extract results
        li_value = float(np.real(li_gen_active.value)) if li_gen_active.value is not None else 0.0
        Lambdai = li_value * np.eye(di)
        ci_value = float(np.real(ci.value)) if ci.value is not None else 0.0

        # Compute Schur_X test matrix with actual values
        Lambdai_active_val = li_value * np.eye(di_active)
        K_test = np.block([
            [
                Lambdai_active_val,
                0.5 * Lambdai_active_val @ (Dalphai_active + Dbetai_active) @ Wi_active,
            ],
            [
                0.5 * Wi_active.T @ (Dalphai_active + Dbetai_active) @ Lambdai_active_val,
                Miprev + Wi_active.T @ Dalphai_active @ Lambdai_active_val @ Dbetai_active @ Wi_active,
            ],
        ])
        Schur_X_test = _symmetrize(K_test - ci_value * Target)

        # Compute Xiprev and Mi
        Xiprev = Miprev + Wi.T @ Dalphai @ Lambdai @ Dbetai @ Wi
        Xiprev = _symmetrize(Xiprev)
        
        Mi = Lambdai - 0.25 * Lambdai @ np.diag(alphai + betai) @ Wi @ np.linalg.pinv(Xiprev) @ Wi.T @ np.diag(alphai + betai) @ Lambdai
        Mi = _symmetrize(Mi)

        # Check solution quality
        Schur_eig_min = _min_eig_sym(Schur_X_test)
        Xiprev_eig_min = _min_eig_sym(Xiprev)
        Mi_eig_min = _min_eig_sym(Mi)
        schur_ok = _all_finite(Schur_X_test) and (Schur_eig_min > 0)

        if ('Solved' in str(problem.status)) and schur_ok and \
                np.isfinite(li_value) and np.isfinite(ci_value) and (ci_value >= 1e-12) and (li_value >= 0) and \
                _all_finite(Xiprev) and (Xiprev_eig_min > 0) and \
                _all_finite(Mi) and (Mi_eig_min > 0):
            status = 'Solved'
        else:
            status = 'Failed'
    
    elif algo == 'CF':
        # Closed-form algorithm (only works when alpha_i * beta_i >= 0)
        
        # Compute Lambda in closed form
        mat = (Dalphai + Dbetai) @ Wi @ np.linalg.pinv(Miprev) @ Wi.T @ (Dalphai + Dbetai)
        max_eig = _max_eig_sym(mat)
        if (not np.isfinite(max_eig)) or (max_eig <= 0):
            return np.eye(di), 0, 'Failed', None, None
        Lambdai = (2.0 / max_eig) * np.eye(di)
        
        # Compute Xiprev and Mi
        Xiprev = Miprev + Wi.T @ Dalphai @ Lambdai @ Dbetai @ Wi
        Xiprev = _symmetrize(Xiprev)
        
        Mi = Lambdai - 0.25 * Lambdai @ (Dalphai + Dbetai) @ Wi @ np.linalg.pinv(Xiprev) @ Wi.T @ (Dalphai + Dbetai) @ Lambdai
        Mi = _symmetrize(Mi)
        
        # Compute ci
        fn = Winext @ np.linalg.pinv(Mi) @ Winext.T
        fn = _symmetrize(fn)
        fn_max_eig = _max_eig_sym(fn)
        ci_value = 1.0 / fn_max_eig if fn_max_eig > 0 else np.nan

        Schur_X_test = np.block([
            [Lambdai - ci_value * (Winext.T @ Winext), 0.5 * Lambdai @ (Dalphai + Dbetai) @ Wi],
            [0.5 * Wi.T @ (Dalphai + Dbetai) @ Lambdai, Miprev + Wi.T @ Dalphai @ Lambdai @ Dbetai @ Wi],
        ])
        Schur_X_test = _symmetrize(Schur_X_test)
        Schur_eig_min = _min_eig_sym(Schur_X_test)
        schur_tol = 1e-14 + 1e-10 * max(1.0, np.linalg.norm(Schur_X_test, 2))
        Xiprev_eig_min = _min_eig_sym(Xiprev)
        Mi_eig_min = _min_eig_sym(Mi)

        if _all_finite(Lambdai) and np.isfinite(ci_value) and (ci_value >= 0) and \
                _all_finite(Schur_X_test) and (Schur_eig_min >= -schur_tol) and \
                _all_finite(Xiprev) and (Xiprev_eig_min > 0) and \
                _all_finite(Mi) and (Mi_eig_min > 0):
            status = 'Solved'
        else:
            status = 'Failed'
    
    else:
        raise ValueError(f'Invalid algorithm: {algo}')
    
    return Lambdai, ci_value, status, Xiprev, Mi
