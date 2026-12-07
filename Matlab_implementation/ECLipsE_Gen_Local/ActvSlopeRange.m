function [slope_low, slope_high] = ActvSlopeRange(actType, z_ranges)
% ActvSlopeRange   Strict analytic slope bounds for activations
%
% [slope_low, slope_high] = ActvSlopeRange(actType, z_ranges)
%   actType    = 'relu' | 'sigmoid' | 'tanh' | 'leakyrelu' | 'elu' | 'silu' | 'swish' | 'softplus'
%   z_ranges   = N×2 array, each row = [z_min, z_max]
%
% Outputs:
%   slope_low  = N×1 vector of min f'(z) over each interval
%   slope_high = N×1 vector of max f'(z) over each interval

N = size(z_ranges,1);
slope_low  = zeros(N,1);
slope_high = zeros(N,1);

alpha = 0.01; % LeakyReLU param
elu_a = 1.0;  % ELU param

for i = 1:N
    z_min = z_ranges(i,1);
    z_max = z_ranges(i,2);

    switch lower(actType)
        case 'relu'
            slope_low(i)  = double(z_min >= 0);
            slope_high(i) = double(z_max > 0);

        case 'leakyrelu'
            slope_low(i)  = (z_max <= 0)*alpha + (z_min >= 0)*1 + (z_min<0 && z_max>0)*alpha;
            slope_high(i) = (z_max <= 0)*alpha + (z_min >= 0)*1 + (z_min<0 && z_max>0)*1;

        case 'sigmoid'
            sig_prime = @(z) exp(-z)./(1+exp(-z)).^2;
            slope_low(i)  = min(sig_prime(z_min), sig_prime(z_max));
            if z_min <= 0 && z_max >= 0
                slope_high(i) = 1/4;
            else
                slope_high(i) = max(sig_prime(z_min), sig_prime(z_max));
            end

        case 'tanh'
            tanh_prime = @(z) 1 - tanh(z).^2;
            slope_low(i)  = min(tanh_prime(z_min), tanh_prime(z_max));
            if z_min <= 0 && z_max >= 0
                slope_high(i) = 1;
            else
                slope_high(i) = max(tanh_prime(z_min), tanh_prime(z_max));
            end

        case 'elu'
            if z_max <= 0
                slope_low(i)  = elu_a*exp(z_min);
                slope_high(i) = elu_a*exp(z_max);
            elseif z_min >= 0
                slope_low(i)  = 1;
                slope_high(i) = 1;
            else
                slope_low(i)  = elu_a*exp(z_min);
                slope_high(i) = 1;
            end
        case {'silu', 'swish'}
            % SiLU (swish): x * sigmoid(x)
            sigmoid = @(x) 1 ./ (1 + exp(-x));
            
            % SiLU derivative: sigmoid(x) * (1 + x * (1 - sigmoid(x)))
            silu_deriv = @(x) sigmoid(x) .* (1 + x .* (1 - sigmoid(x)));
            
            % The derivative has exactly two critical points, its global
            % minimum at -z_star and its global maximum at z_star, where
            % z_star solves x * tanh(x/2) = 2
            z_star = 2.399357280515468;
            
            all_values = silu_deriv([z_min, z_max]);
            if z_min <= -z_star && -z_star <= z_max
                all_values(end+1) = silu_deriv(-z_star) - 1e-12;
            end
            if z_min <= z_star && z_star <= z_max
                all_values(end+1) = silu_deriv(z_star) + 1e-12;
            end
            
            slope_low(i) = min(all_values);
            slope_high(i) = max(all_values);

        case 'softplus'
            sig = @(z) 1./(1+exp(-z));
            slope_low(i) = min(sig(z_min), sig(z_max));
            slope_high(i) = max(sig(z_min), sig(z_max));

        otherwise
            error('Unknown activation "%s".', actType)
    end
end
end
