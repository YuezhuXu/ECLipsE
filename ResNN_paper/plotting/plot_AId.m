%% plot_AId.m
% Panels for the moderately sized identity-skip ELU ResNNs.
% Plain script: press Run.
%
% Raw data: ./results/random_AId_elu/  (rows = widths, columns = depths)
% Output:   ./plotting/figures/random_AId_elu/
%   AId_width40_lip_d10.pdf, AId_width40_lip_d1.pdf, AId_width40_lip_d01.pdf,
%   AId_width40_time_d01.pdf  (fixed width, x = number of layers)
%   AId_depth20_lip_d10.pdf, AId_depth20_lip_d1.pdf, AId_depth20_lip_d01.pdf,
%   AId_depth20_time_d01.pdf  (fixed depth, x = number of neurons)
%   AId_legend.pdf
% Each PDF also has a .png copy.
%
% Colors: each variant has one hue (Acc red, Fast blue, CF green),
% dark for Ours and light for EGL. Ours = solid with circles,
% EGL = dashed with squares. Other methods use medium tones:
% LipLT purple, LipSDP-neuron-sep orange, LipSDP-layer-sep brown,
% GLipSDP teal.
% The sampled lower bound is light gray with circles, and the region
% below it is shaded. All other curves are certified upper bounds.
% Lipschitz values are normalized by Trivial_Lip.csv.
% A red cross marks the last valid point before a failure (NaN).
% All axes are log scale in y.

clear;
close all;
clc;

%% Settings

fixed_neuron = 40;
fixed_layer = 20;
neuron_values = [20, 30, 40, 50];     % CSV rows
layer_values = [2, 5, 10, 20, 30];    % CSV columns
grid_name = 'random_AId_elu';
file_prefix = 'AId';

% Sizes in inches. Four panels fill one row of a figure in the paper.
font_size = 7;
panel_size = [1.715, 1.35];
axes_box = [0.40, 0.30, 1.245, 0.85];   % [left, bottom, width, height]
legend_size = [7.0, 0.30];
legend_columns = 6;

% Global baselines: name, Lip file, time file, line style, marker, color
global_baselines = { ...
    'LipLT', 'LipLT_Lip', 'LipLT_time', ...
        '-.', 'd', [0.482, 0.196, 0.580]; ...
    'LipSDP-neuron-sep', 'LipSDP_Separate_Lip_neuron', ...
        'LipSDP_Separate_time_neuron', '--', '^', [0.878, 0.510, 0.078]; ...
    'LipSDP-layer-sep', 'LipSDP_Separate_Lip_layer', ...
        'LipSDP_Separate_time_layer', '-.', '^', [0.549, 0.318, 0.039]; ...
    'GLipSDP', 'GLipSDP_Lip', 'GLipSDP_time', ...
        ':', '*', [0.208, 0.592, 0.561]};

%% Directories

plotting_dir = fileparts(mfilename('fullpath'));
if isempty(plotting_dir)
    plotting_dir = pwd;
end
data_dir = fullfile(fileparts(plotting_dir), 'results', grid_name);
output_dir = fullfile(plotting_dir, 'figures', grid_name);
if ~isfolder(data_dir)
    error('Data directory not found:\n%s', data_dir);
end
if ~isfolder(output_dir)
    mkdir(output_dir);
end

%% Colors and radii

% One hue per variant: dark for Ours, light for EGL.
variants = {'Acc', 'Fast', 'CF'};
ours_colors = {[0.698, 0.094, 0.169], [0.129, 0.400, 0.675], [0.106, 0.471, 0.216]};
egl_colors = {[0.937, 0.549, 0.576], [0.573, 0.773, 0.871], [0.600, 0.839, 0.561]};

% Panel order of the radii.
radius_tags = {'dz10', 'dz1', 'dz01'};
radius_file_tags = {'d10', 'd1', 'd01'};
radius_values = [10, 1, 0.1];
time_tag = 'dz01';

lower_bound_color = [0.62, 0.62, 0.62];
lower_bound_shade = [0.92, 0.92, 0.92];

%% Read data

dims = [numel(neuron_values), numel(layer_values)];
read = @(name) read_csv_matrix(fullfile(data_dir, [name, '.csv']), dims);
trivial_lip = read('Trivial_Lip');

% Global baselines (plotted first, so they lie underneath).
series = {};
for b = 1:size(global_baselines, 1)
    s = struct();
    s.name = global_baselines{b, 1};
    s.style = global_baselines{b, 4};
    s.marker = global_baselines{b, 5};
    s.color = global_baselines{b, 6};
    s.width = 0.9;
    lip = normalize_lipschitz(read(global_baselines{b, 2}), trivial_lip);
    s.lip = {lip, lip, lip};
    s.time = read(global_baselines{b, 3});
    series{end + 1} = s; %#ok<SAGROW>
end

% EGL (dashed, squares), then Ours (solid, circles) on top.
method_prefix = {'EGL', 'Ours'};
method_file = {'ECLipsE_Gen_Local_Separate_%s_%s_%s', 'Ours_%s_%s_%s'};
method_style = {'--', '-'};
method_marker = {'s', 'o'};
method_width = [1.0, 1.1];
method_colors = {egl_colors, ours_colors};
for m = 1:2
    for v = 1:numel(variants)
        s = struct();
        s.name = sprintf('%s-%s', method_prefix{m}, variants{v});
        s.style = method_style{m};
        s.marker = method_marker{m};
        s.color = method_colors{m}{v};
        s.width = method_width(m);
        s.lip = cell(1, 3);
        for r = 1:3
            s.lip{r} = normalize_lipschitz(read(sprintf( ...
                method_file{m}, variants{v}, 'Lip', radius_tags{r})), trivial_lip);
        end
        s.time = read(sprintf(method_file{m}, variants{v}, 'time', time_tag));
        series{end + 1} = s; %#ok<SAGROW>
    end
end

lower_bound = cell(1, 3);
for r = 1:3
    lower_bound{r} = normalize_lipschitz( ...
        read(['SampledJacobianLowerBound_Lip_', radius_tags{r}]), trivial_lip);
end

%% Sweeps: file tag, x values, extraction, x label

sweeps = { ...
    sprintf('width%d', fixed_neuron), layer_values, ...
        @(M) M(neuron_values == fixed_neuron, :), 'Number of layers'; ...
    sprintf('depth%d', fixed_layer), neuron_values, ...
        @(M) M(:, layer_values == fixed_layer).', 'Number of neurons'};

%% One PDF per panel

for row = 1:2
    x = sweeps{row, 2};
    pick = sweeps{row, 3};

    % Normalized Lipschitz estimates, one panel per radius.
    for col = 1:3
        [fig, ax] = new_panel(panel_size, axes_box, font_size);
        y_lower = pick(lower_bound{col});
        plot(ax, x, y_lower, '-', 'Marker', 'o', 'Color', lower_bound_color, ...
            'MarkerFaceColor', lower_bound_color, 'LineWidth', 1.0, 'MarkerSize', 3);
        for k = 1:numel(series)
            plot_series(ax, x, pick(series{k}.lip{col}), series{k});
        end
        add_log_y_margin(ax, 0.08);
        shade_below(ax, x, y_lower, lower_bound_shade);
        title(ax, sprintf('\\delta_z = %g', radius_values(col)), ...
            'FontSize', font_size, 'FontWeight', 'normal');
        if col == 1
            ylabel(ax, 'Normalized estimate', 'FontSize', font_size);
        end
        finish_axes(ax, x, sweeps{row, 4}, font_size);
        save_panel(fig, panel_size, fullfile(output_dir, sprintf( ...
            '%s_%s_lip_%s', file_prefix, sweeps{row, 1}, radius_file_tags{col})));
    end

    % Computation time at delta_z = 0.1.
    [fig, ax] = new_panel(panel_size, axes_box, font_size);
    for k = 1:numel(series)
        plot_series(ax, x, pick(series{k}.time), series{k});
    end
    add_log_y_margin(ax, 0.08);
    title(ax, '\delta_z = 0.1', 'FontSize', font_size, 'FontWeight', 'normal');
    ylabel(ax, 'Time (s)', 'FontSize', font_size);
    finish_axes(ax, x, sweeps{row, 4}, font_size);
    save_panel(fig, panel_size, fullfile(output_dir, sprintf( ...
        '%s_%s_time_d01', file_prefix, sweeps{row, 1})));
end

%% Legend as its own PDF
% Drawn by hand on a fixed grid (legend_columns per row), so nothing is cut.

legend_entries = {};
order = [size(global_baselines, 1) + (4:6), size(global_baselines, 1) + (1:3), ...
    1:size(global_baselines, 1)];   % Ours, EGL, then baselines
for k = order
    legend_entries{end + 1} = series{k}; %#ok<SAGROW>
end
lb = struct('name', 'Sampled lower bound', 'style', '-', 'marker', 'o', ...
    'color', lower_bound_color, 'width', 1.0);
legend_entries{end + 1} = lb;
draw_legend(legend_entries, legend_size, legend_columns, font_size, ...
    fullfile(output_dir, [file_prefix, '_legend']));

%% Local functions

function [fig, ax] = new_panel(panel_size, axes_box, font_size)
    fig = figure('Color', 'w', 'Units', 'inches', ...
        'Position', [1, 1, panel_size(1), panel_size(2)]);
    ax = axes(fig, 'Units', 'inches');
    % Fixed plot box, so that all panels line up.
    try
        ax.PositionConstraint = 'innerposition';
    catch
        ax.ActivePositionProperty = 'position'; %#ok<*ACTPP>
    end
    ax.Position = axes_box;
    hold(ax, 'on');
    box(ax, 'on');
    grid(ax, 'on');
    set(ax, 'YScale', 'log', 'FontSize', font_size, 'LineWidth', 0.5);
end

function finish_axes(ax, x, x_label, font_size)
    pad = 0.05 * (max(x) - min(x));
    set(ax, 'XTick', x, 'XLim', [min(x) - pad, max(x) + pad]);
    xlabel(ax, x_label, 'FontSize', font_size);
    % Labeled decades on the log y-axis (at most four), no minor ticks.
    y_limits = ylim(ax);
    k_low = ceil(log10(y_limits(1)));
    k_high = floor(log10(y_limits(2)));
    if k_high >= k_low
        step = max(1, ceil((k_high - k_low + 1) / 4));
        k = fliplr(k_high:-step:k_low);
        set(ax, 'YTick', 10.^k, 'YTickLabel', ...
            arrayfun(@(e) sprintf('10^{%d}', e), k, 'UniformOutput', false));
    end
    set(ax, 'YMinorTick', 'off', 'YMinorGrid', 'off');
end

function draw_legend(entries, legend_size, num_columns, font_size, base_name)
    width = legend_size(1);
    height = legend_size(2);
    num_rows = ceil(numel(entries) / num_columns);
    fig = figure('Color', 'w', 'Units', 'inches', ...
        'Position', [1, 1, width, height]);
    ax = axes(fig, 'Units', 'normalized', 'Position', [0, 0, 1, 1], ...
        'XLim', [0, width], 'YLim', [0, height], 'Visible', 'off');
    hold(ax, 'on');
    column_width = width / num_columns;
    row_height = height / num_rows;
    token = 0.22;   % length of the line sample, inches
    for k = 1:numel(entries)
        s = entries{k};
        row = ceil(k / num_columns);
        col = k - (row - 1) * num_columns;
        x0 = (col - 1) * column_width + 0.04;
        y0 = height - (row - 0.5) * row_height;
        plot(ax, [x0, x0 + token], [y0, y0], 'LineStyle', s.style, ...
            'Color', s.color, 'LineWidth', s.width);
        h = plot(ax, x0 + token / 2, y0, 'LineStyle', 'none', ...
            'Marker', s.marker, 'Color', s.color, 'MarkerSize', 3.5);
        if ~strcmp(s.marker, '*')
            h.MarkerFaceColor = s.color;
        end
        text(ax, x0 + token + 0.05, y0, s.name, 'FontSize', font_size, ...
            'VerticalAlignment', 'middle', 'HorizontalAlignment', 'left');
    end
    save_panel(fig, legend_size, base_name);
end

function save_panel(fig, fig_size, base_name)
    % Exact page size, no cropping, so every panel has the same size.
    set(fig, 'PaperUnits', 'inches', 'PaperSize', fig_size, ...
        'PaperPosition', [0, 0, fig_size]);
    try
        print(fig, [base_name, '.pdf'], '-dpdf', '-vector');
    catch
        print(fig, [base_name, '.pdf'], '-dpdf', '-painters');
    end
    print(fig, [base_name, '.png'], '-dpng', '-r300');
    close(fig);
end

function plot_series(ax, x, y, s)
    x = x(:).';
    y = y(:).';
    color = s.color;
    valid = isfinite(y) & y > 0;
    h = plot(ax, x, y, 'LineStyle', s.style, 'Marker', s.marker, ...
        'MarkerIndices', find(valid), 'Color', color, ...
        'LineWidth', s.width, 'MarkerSize', 3.5);
    if ~strcmp(s.marker, '*')
        h.MarkerFaceColor = color;
    end
    cross = find(valid(1:end-1) & ~valid(2:end));
    if ~isempty(cross)
        plot(ax, x(cross), y(cross), 'LineStyle', 'none', 'Marker', 'x', ...
            'Color', [0.88, 0.00, 0.00], 'LineWidth', 1.4, 'MarkerSize', 6);
    end
end

function shade_below(ax, x, y_lower, shade_color)
    % Region below the sampled lower bound: no valid upper bound lies there.
    y_limits = ylim(ax);
    x = x(:).';
    y_lower = y_lower(:).';
    keep = isfinite(y_lower) & y_lower > 0;
    x = x(keep);
    y_lower = y_lower(keep);
    patch(ax, [x, fliplr(x)], [y_lower, y_limits(1) * ones(size(x))], ...
        shade_color, 'EdgeColor', 'none');
    uistack(findobj(ax, 'Type', 'patch'), 'bottom');
    ylim(ax, y_limits);
end

function matrix = read_csv_matrix(filename, dims)
    if ~isfile(filename)
        error('Required CSV file not found:\n%s', filename);
    end
    matrix = readmatrix(filename);
    if ~isequal(size(matrix), dims)
        error('Unexpected matrix size in:\n%s\nExpected %d-by-%d, found %d-by-%d.', ...
            filename, dims(1), dims(2), size(matrix, 1), size(matrix, 2));
    end
end

function normalized = normalize_lipschitz(raw_lipschitz, trivial_lipschitz)
    normalized = raw_lipschitz ./ trivial_lipschitz;
    normalized(~isfinite(trivial_lipschitz) | trivial_lipschitz <= 0) = NaN;
    normalized(~isfinite(normalized) | normalized <= 0) = NaN;
end

function add_log_y_margin(ax, relative_margin)
    y_all = [];
    lines = findobj(ax, 'Type', 'line');
    for k = 1:numel(lines)
        y = lines(k).YData;
        y_all = [y_all, y(isfinite(y) & y > 0)]; %#ok<AGROW>
    end
    if isempty(y_all)
        return;
    end
    log_min = log10(min(y_all));
    log_max = log10(max(y_all));
    span = max(log_max - log_min, 1);
    ylim(ax, 10.^[log_min - relative_margin * span, log_max + relative_margin * span]);
end
