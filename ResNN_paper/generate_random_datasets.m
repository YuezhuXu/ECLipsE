% GENERATE_RANDOM_DATASETS  Generate the two random ResNN grids.
% Plain script: press Run.
% Identity-skip grid: A = I, ELU, depths [2, 5, 10, 20, 30],
%   widths [20, 30, 40, 50], d0 = dN = 5.
% Full-skip grid: dense A, leaky ReLU, depths [20, 30, 40, 50, 60],
%   widths [40, 60, 80, 100], d0 = 5, dN = 2.
% Output: datasets/random_AId_elu/, datasets/random_full_leakyrelu/

clear; clc;
addpath(fileparts(mfilename('fullpath')));
zc = [-8.8; 12.7; -1.1; 20.3; 5.4];

ResNN_random([2, 5, 10, 20, 30], [20, 30, 40, 50], 'elu', true, zc);
ResNN_random([20, 30, 40, 50, 60], [40, 60, 80, 100], ...
    'leakyrelu', false, zc);
