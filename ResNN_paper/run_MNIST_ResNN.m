% RUN_MNIST_RESNN  Run every method on the MNIST-trained ResNN.
% Plain script: press Run (after python MNIST_ResNN/train_mnist_resnn.py).
% Each line runs the main script in the corresponding method folder. The
% last line stores the trivial bounds of all networks, which the plotting
% scripts use for normalization.
% Output: results/mnist_resnn/ and results/<grid>/Trivial_Lip.csv

run(fullfile(fileparts(mfilename('fullpath')), 'Ours', ...
    'main_MNIST_ResNN_Ours.m'));
run(fullfile(fileparts(mfilename('fullpath')), ...
    'ECLipsE-Gen-Local_Separate', 'main_MNIST_ResNN_EGL.m'));
run(fullfile(fileparts(mfilename('fullpath')), 'LipSDP', ...
    'main_MNIST_ResNN_LipSDP.m'));
run(fullfile(fileparts(mfilename('fullpath')), 'LipLT', ...
    'main_MNIST_ResNN_LipLT.m'));
run(fullfile(fileparts(mfilename('fullpath')), ...
    'SampledJacobianLowerBound', ...
    'main_MNIST_ResNN_SampledJacobianLowerBound.m'));
addpath(fileparts(mfilename('fullpath')));
calculate_trivial_lipschitz_bounds();
