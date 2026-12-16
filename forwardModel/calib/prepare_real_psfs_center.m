clear;
close all;
clc;

%% Paths
script_path = mfilename('fullpath');
if isempty(script_path)
    error('Save this script before running it.');
end

script_dir = fileparts(script_path);

% This fallback makes the staged copy runnable before it is installed.
if ~isfolder(fullfile(script_dir, 'avg'))
    script_dir = ['C:\Users\fayl\PV_v2-calib\forwardModel\', ...         
        '20261030-calib-v2-probe3'];
end

input_dir = fullfile(script_dir, 'avg');

% Keep the peak-centered result separate from the earlier fixed crops.
output_dir = fullfile(script_dir, 'processed_real_psfs_center');
preview_dir = fullfile(output_dir, 'preview');
box_preview_dir = fullfile(preview_dir, 'crop_boxes');

if ~exist(output_dir, 'dir'), mkdir(output_dir); end
if ~exist(preview_dir, 'dir'), mkdir(preview_dir); end
if ~exist(box_preview_dir, 'dir'), mkdir(box_preview_dir); end

bg_path = fullfile(input_dir, 'bg_avg.png');
if ~isfile(bg_path)
    error('Background image not found:\n%s', bg_path);
end

%% Depth order for the 300-um DOF calibration
depth_um = -200:50:200;
file_names = {
    '00_-200_avg.png'
    '01_-150_avg.png'
    '02_-100_avg.png'
    '03_-50_avg.png'
    '04_0_avg.png'
    '05_50_avg.png'
    '06_100_avg.png'
    '07_150_avg.png'
    '08_200_avg.png'
};

for depth_idx = 1:numel(file_names)
    image_path = fullfile(input_dir, file_names{depth_idx});
    if ~isfile(image_path)
        error('Calibration image not found:\n%s', image_path);
    end
end

%% Crop and peak-search settings
crop_size = 320;
half_crop = crop_size / 2;
num_depths = numel(depth_um);
num_positions = 25;

% Approximate fixed 5-by-5 grid centers. Each actual center is detected
% independently at every depth inside a local window around these points.
expected_x_values = [1160, 1860, 2560, 3260, 3960];
expected_y_values = [ 460, 1160, 1860, 2560, 3260];
[expected_grid_x, expected_grid_y] = meshgrid( ...
    expected_x_values, expected_y_values);
expected_centers_x = reshape(expected_grid_x.', [], 1);
expected_centers_y = reshape(expected_grid_y.', [], 1);

% The local search prevents one field position from locking onto a nearby
% pinhole. Smoothing prevents one isolated hot pixel from becoming center.
search_radius = 100;
smooth_sigma = 2;
refine_radius = 6;
border_width = 10;
box_width = 3;

%% Load background
bg = im2double(imread(bg_path));
if size(bg, 3) == 3, bg = rgb2gray(bg); end
[image_height, image_width] = size(bg);

% Verify that all possible crop locations remain inside the sensor frame.
for pos_idx = 1:num_positions
    if expected_centers_x(pos_idx)-search_radius-half_crop+1 < 1 || ...
            expected_centers_x(pos_idx)+search_radius+half_crop > image_width || ...
            expected_centers_y(pos_idx)-search_radius-half_crop+1 < 1 || ...
            expected_centers_y(pos_idx)+search_radius+half_crop > image_height
        error(['Search/crop region for position %d can leave the ', ...
            'sensor image. Reduce search_radius or correct the grid.'], ...
            pos_idx);
    end
end

%% Output arrays
all_psfs = zeros(crop_size, crop_size, num_depths, ...
    num_positions, 'single');
detected_centers_x = zeros(num_positions, num_depths);
detected_centers_y = zeros(num_positions, num_depths);
peak_values = zeros(num_positions, num_depths);

fprintf('Input folder: %s\n', input_dir);
fprintf('Output folder: %s\n', output_dir);
fprintf(['Each crop will place its detected local brightness maximum ', ...
    'at MATLAB pixel (160,160).\n']);

%% Process one full-resolution depth image at a time
for depth_idx = 1:num_depths
    image_path = fullfile(input_dir, file_names{depth_idx});
    original = im2double(imread(image_path));
    if size(original, 3) == 3, original = rgb2gray(original); end

    if ~isequal(size(original), size(bg))
        error('Image size differs from background: %s', image_path);
    end

    corrected = original - bg;
    corrected(corrected < 0) = 0;

    % Full-resolution diagnostic image for this depth.
    preview_base = im2uint8(mat2gray(original));
    preview_rgb = repmat(preview_base, 1, 1, 3);

    for pos_idx = 1:num_positions
        expected_x = expected_centers_x(pos_idx);
        expected_y = expected_centers_y(pos_idx);

        search_x1 = expected_x - search_radius;
        search_x2 = expected_x + search_radius;
        search_y1 = expected_y - search_radius;
        search_y2 = expected_y + search_radius;
        search_region = corrected(search_y1:search_y2, ...
            search_x1:search_x2);

        % First find the stable maximum of a lightly smoothed image.
        smoothed_search = imgaussfilt(search_region, smooth_sigma);
        [~, smooth_index] = max(smoothed_search(:));
        [smooth_y, smooth_x] = ind2sub(size(smoothed_search), ...
            smooth_index);

        % Then refine to the actual brightest raw pixel near that maximum.
        refine_x1 = max(1, smooth_x-refine_radius);
        refine_x2 = min(size(search_region, 2), ...
            smooth_x+refine_radius);
        refine_y1 = max(1, smooth_y-refine_radius);
        refine_y2 = min(size(search_region, 1), ...
            smooth_y+refine_radius);
        refine_region = search_region(refine_y1:refine_y2, ...
            refine_x1:refine_x2);
        [peak_value, refine_index] = max(refine_region(:));
        [refine_local_y, refine_local_x] = ind2sub( ...
            size(refine_region), refine_index);

        peak_x_in_search = refine_x1 + refine_local_x - 1;
        peak_y_in_search = refine_y1 + refine_local_y - 1;
        center_x = search_x1 + peak_x_in_search - 1;
        center_y = search_y1 + peak_y_in_search - 1;

        detected_centers_x(pos_idx, depth_idx) = center_x;
        detected_centers_y(pos_idx, depth_idx) = center_y;
        peak_values(pos_idx, depth_idx) = peak_value;

        x_start = center_x-half_crop+1;
        x_end = center_x+half_crop;
        y_start = center_y-half_crop+1;
        y_end = center_y+half_crop;

        psf = corrected(y_start:y_end, x_start:x_end);

        % Remove residual constant background from crop-border pixels.
        border_mask = false(size(psf));
        border_mask(1:border_width, :) = true;
        border_mask(end-border_width+1:end, :) = true;
        border_mask(:, 1:border_width) = true;
        border_mask(:, end-border_width+1:end) = true;
        residual_background = median(psf(border_mask));
        psf = psf - residual_background;
        psf(psf < 0) = 0;

        % Normalize by the brightest pixel, matching the older PSF processing method.
        psf_peak = max(psf(:));
        if psf_peak <= eps
            error('Empty PSF at position %d, depth %+d um.', ...
                pos_idx, depth_um(depth_idx));
        end
        psf = psf / psf_peak;
        all_psfs(:, :, depth_idx, pos_idx) = single(psf);

        % Save a peak-normalized crop preview.
        position_dir = fullfile(preview_dir, ...
            sprintf('psf_depth_%02d', pos_idx));
        if ~exist(position_dir, 'dir'), mkdir(position_dir); end
        crop_preview = psf / max(psf(:));
        preview_name = sprintf('psf_%02d_z%+04dum_centered.png', ...
            depth_idx-1, depth_um(depth_idx));
        imwrite(crop_preview, fullfile(position_dir, preview_name));

        % Draw the actual depth-specific crop as a red box.
        preview_rgb(y_start:y_start+box_width-1, x_start:x_end, 1) = 255;
        preview_rgb(y_start:y_start+box_width-1, x_start:x_end, 2:3) = 0;
        preview_rgb(y_end-box_width+1:y_end, x_start:x_end, 1) = 255;
        preview_rgb(y_end-box_width+1:y_end, x_start:x_end, 2:3) = 0;
        preview_rgb(y_start:y_end, x_start:x_start+box_width-1, 1) = 255;
        preview_rgb(y_start:y_end, x_start:x_start+box_width-1, 2:3) = 0;
        preview_rgb(y_start:y_end, x_end-box_width+1:x_end, 1) = 255;
        preview_rgb(y_start:y_end, x_end-box_width+1:x_end, 2:3) = 0;
    end

    box_name = sprintf('crop_boxes_z%+04dum.png', depth_um(depth_idx));
    imwrite(preview_rgb, fullfile(box_preview_dir, box_name));

    fprintf('Processed depth %+d um (%d/%d).\n', ...
        depth_um(depth_idx), depth_idx, num_depths);
end

%% Verify that each saved crop's brightest point is centered
max_rows = zeros(num_positions, num_depths);
max_cols = zeros(num_positions, num_depths);
for pos_idx = 1:num_positions
    for depth_idx = 1:num_depths
        psf = all_psfs(:, :, depth_idx, pos_idx);
        [~, max_index] = max(psf(:));
        [max_rows(pos_idx, depth_idx), ...
            max_cols(pos_idx, depth_idx)] = ind2sub(size(psf), max_index);
    end
end

if any(max_rows(:) ~= half_crop) || any(max_cols(:) ~= half_crop)
    warning(['Some normalized crops do not have their maximum exactly at ', ...
        '(160,160). Inspect center_diagnostics.csv and crop previews.']);
end

%% Save one 320-by-320-by-11 stack per spatial position
for pos_idx = 1:num_positions
    psfs = all_psfs(:, :, :, pos_idx); %#ok<NASGU>
    center_x = detected_centers_x(pos_idx, :); %#ok<NASGU>
    center_y = detected_centers_y(pos_idx, :); %#ok<NASGU>
    save(fullfile(output_dir, sprintf('psf_depth_%02d.mat', pos_idx)), ...
        'psfs', 'depth_um', 'center_x', 'center_y', '-v7.3');
end

save(fullfile(output_dir, 'all_real_psfs_center.mat'), ...
    'all_psfs', 'depth_um', 'expected_centers_x', ...
    'expected_centers_y', 'detected_centers_x', ...
    'detected_centers_y', 'peak_values', '-v7.3');

%% Save center coordinates and shifts as a CSV diagnostic
position_column = repelem((1:num_positions).', num_depths);
depth_column = repmat(depth_um(:), num_positions, 1);
expected_x_column = repelem(expected_centers_x, num_depths);
expected_y_column = repelem(expected_centers_y, num_depths);
detected_x_column = reshape(detected_centers_x.', [], 1);
detected_y_column = reshape(detected_centers_y.', [], 1);
shift_x_column = detected_x_column - expected_x_column;
shift_y_column = detected_y_column - expected_y_column;
peak_column = reshape(peak_values.', [], 1);
max_row_column = reshape(max_rows.', [], 1);
max_col_column = reshape(max_cols.', [], 1);

center_table = table(position_column, depth_column, ...
    expected_x_column, expected_y_column, ...
    detected_x_column, detected_y_column, ...
    shift_x_column, shift_y_column, peak_column, ...
    max_row_column, max_col_column, ...
    'VariableNames', {'Position', 'Depth_um', 'ExpectedX', 'ExpectedY', ...
    'DetectedX', 'DetectedY', 'ShiftX', 'ShiftY', 'RawPeak', ...
    'CropMaxRow', 'CropMaxColumn'});
writetable(center_table, fullfile(output_dir, ...
    'center_diagnostics.csv'));

fprintf('\nFinished: %d spatial positions x %d depths.\n', ...
    num_positions, num_depths);
fprintf('Centered PSFs: %s\n', output_dir);
fprintf('Red-box previews: %s\n', box_preview_dir);
fprintf('Center diagnostics: %s\n', fullfile(output_dir, ...
    'center_diagnostics.csv'));
