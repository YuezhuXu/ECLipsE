function [lo, hi, info] = resnn_preactivation_interval(W, M, v_center, delta, opts)
%RESNN_PREACTIVATION_INTERVAL Compute certified neuronwise intervals.

M = 0.5 * (M + M');
if all(isfinite(M(:)))
    eig_M = eig(M);
    min_eig_M = min(real(eig_M));
else
    min_eig_M = -Inf;
end
okM = isfinite(min_eig_M) && (min_eig_M > 0);
if ~okM
    error('ResNNLip:MetricNotPD', ...
          ['The metric M is not strictly positive definite. ' ...
           'min eig = %.3e.'], min_eig_M);
end

M_dagger = pinv(M);
Y = M_dagger * W';
if any(~isfinite(Y(:)))
    error('ResNNLip:MetricSolveFailed', ...
          'The preactivation metric solve produced a nonfinite value.');
end

q = real(sum(W .* Y', 2));
q_tol = opts.tol_psd_rel * max(norm(W * Y, 2), 1);
if any(~isfinite(q)) || any(q < -q_tol)
    error('ResNNLip:InvalidNeuronMetric', ...
          'A neuron metric is materially negative or nonfinite.');
end
q = max(q, 0);
radius = delta * sqrt(q);
lo = v_center(:) - radius;
hi = v_center(:) + radius;

info.q = q;
info.radius = radius;
info.min_eig_M = min_eig_M;
end
