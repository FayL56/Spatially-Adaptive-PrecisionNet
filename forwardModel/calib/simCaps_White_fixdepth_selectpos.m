
clear;
clc;

%% ============================================================
%  FAST REAL-PSF TRAINING DATA GENERATION
%  Selected spatial/depth PSFs x source images
%
%  Optimizations:
%   1. Original double-precision conv2 convolution
%   2. Precomputed padded PSFs
%   3. CPU parallel processing with parfor
%   4. Deterministic random streams per sample
%   5. Resume previously generated images
%% ============================================================

%% Paths
script_path = mfilename('fullpath');
if isempty(script_path)
    error('Save this script before running it.');
end

script_dir = fileparts(script_path);

% Resolve paths from this file, independent of the MATLAB working directory.
forward_model_dir = fileparts(fileparts(script_dir));
raw_path = fullfile(forward_model_dir, 'selected_data_withusaf');
psf_dir = fullfile(script_dir, 'processed_real_psfs_center', 'mat_selected');

% Separate selected-PSF results from previously generated full-stack data.
training_root = fullfile(forward_model_dir, 'Training_Data', ...
    '20261030-calib-v2-probe3-selected');

processed_path_cap = fullfile(training_root, 'train_capture_select');
processed_path_gt = fullfile(training_root, 'train_groundtruth_select');
processed_path_valcap = fullfile(training_root, 'val_capture_select');
processed_path_valgt = fullfile(training_root, 'val_groundtruth_select');

output_dirs = {processed_path_cap, processed_path_gt, ...
    processed_path_valcap, processed_path_valgt};

for k = 1:numel(output_dirs)
    if ~isfolder(output_dirs{k})
        mkdir(output_dirs{k});
    end
end

if ~isfolder(raw_path)
    error('Source-image folder not found: %s', raw_path);
end

if ~isfolder(psf_dir)
    error('PSF folder not found: %s', psf_dir);
end

%% Simulation settings
sensRes_y = 640;
sensRes_x = 640;

target_size_y = 320;
target_size_x = 320;

psf_crop_size = 320;

% Discover retained files; deleted spatial positions may leave gaps.
psf_files = dir(fullfile(psf_dir, 'psf_depth_*.mat'));
spatial_positions = [];
for file_idx = 1:numel(psf_files)
    token = regexp(psf_files(file_idx).name, ...
        '^psf_depth_(\d+)\.mat$', 'tokens', 'once');
    if ~isempty(token)
        spatial_positions(end+1) = str2double(token{1}); %#ok<SAGROW>
    end
end
spatial_positions = sort(spatial_positions);
if isempty(spatial_positions)
    error('No spatial PSF stacks found in: %s', psf_dir);
end
% Each selected file has its own depth list. Validate before starting workers.
allowed_depth_um = -200:50:200;
selected_layer_count = 0;
for spatial_idx = spatial_positions
    psf_name = fullfile(psf_dir, sprintf('psf_depth_%02d.mat', spatial_idx));
    psf_data = load(psf_name, 'psfs', 'depth_um');
    if ~isfield(psf_data, 'psfs') || ~isfield(psf_data, 'depth_um')
        error('Missing psfs or depth_um variable: %s', psf_name);
    end
    depths = double(psf_data.depth_um(:).');
    if size(psf_data.psfs,1) ~= psf_crop_size || ...
       size(psf_data.psfs,2) ~= psf_crop_size || ...
       isempty(depths) || size(psf_data.psfs,3) ~= numel(depths) || ...
       any(~ismember(depths, allowed_depth_um)) || ...
       any(diff(depths) <= 0)
        error('Invalid selected PSF dimensions or depth labels: %s', psf_name);
    end
    selected_layer_count = selected_layer_count + numel(depths);
end

%% Run controls
test_mode = false;
test_image_count = 20;

resume_existing = true;

% Set false to execute without Parallel Computing Toolbox.
use_parallel = true;

% Set 0 to use the existing/default MATLAB pool size.
% Start conservatively to avoid saturating storage bandwidth.
num_workers = 4;


%% Load source file list
image_extensions = ...
    {'*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp'};

files = [];

for k = 1:numel(image_extensions)
    files = [files; dir(fullfile(raw_path, ...
        image_extensions{k}))]; %#ok<AGROW>
end

if isempty(files)
    error('No source images found in: %s', raw_path);
end

[~, sort_idx] = sort({files.name});
files = files(sort_idx);

num_images = numel(files);

if test_mode
    img_num = min(test_image_count, num_images);
else
    img_num = num_images;
end

selected = 1:img_num;

% Prebuild input paths.
source_paths = cell(img_num, 1);

for k = 1:img_num
    source_paths{k} = fullfile(raw_path, files(selected(k)).name);
end

%% Parallel pool
if use_parallel
    pool = gcp('nocreate');

    if isempty(pool)
        if num_workers > 0
            parpool('local', num_workers);
        else
            parpool('local');
        end
    elseif num_workers > 0 && pool.NumWorkers ~= num_workers
        fprintf('Using existing pool of %d workers.\n', ...
            pool.NumWorkers);
    end
end

%% Output crop indices
crop_y_idx = 161:480;
crop_x_idx = 161:480;

%% Dataset generation
total_pairs = selected_layer_count * img_num;

fprintf('\n============================================\n');
fprintf('Real PSF simulation\n');
fprintf('Spatial positions: %d\n', numel(spatial_positions));
fprintf('Selected spatial/depth PSFs: %d\n', selected_layer_count);
fprintf('Source images: %d\n', img_num);
fprintf('Expected pairs: %d\n', total_pairs);
fprintf('============================================\n\n');

total_generated = 0;
total_skipped = 0;
total_empty = 0;

t_start = tic;

for spatial_idx = spatial_positions

    psf_name = fullfile(psf_dir, ...
        sprintf('psf_depth_%02d.mat', spatial_idx));

    if ~isfile(psf_name)
        error('Missing PSF file: %s', psf_name);
    end
    psf_data = load(psf_name, 'psfs', 'depth_um');

    if ~isfield(psf_data, 'psfs')
        error('Missing psfs variable: %s', psf_name);
    end

    psfs = psf_data.psfs;

    if size(psfs,1) ~= psf_crop_size || ...
       size(psfs,2) ~= psf_crop_size
        error('Unexpected PSF dimensions in %s', psf_name);
    end

    % Use every retained layer and its corresponding physical depth label.
    depth_um = double(psf_data.depth_um(:).');

    for depth_idx = 1:numel(depth_um)

        depth = depth_um(depth_idx);

        %% Validate the loaded PSF and pad as in the original conv2 method
        psf = double(psfs(:,:,depth_idx));
        psf(psf < 0) = 0;

        psf_energy = sum(psf(:));

        if psf_energy <= eps
            error('Empty PSF at spatial %d, depth %d', ...
                spatial_idx, depth);
        end

        % Use the loaded PSF directly; no additional intensity normalization.
        psf_pad = zeros(sensRes_y, sensRes_x);
        center_y = sensRes_y / 2;
        center_x = sensRes_x / 2;
        psf_pad(center_y-psf_crop_size/2+1:center_y+psf_crop_size/2, ...
            center_x-psf_crop_size/2+1:center_x+psf_crop_size/2) = psf;

        %% Prebuild output filenames
        output_gt_paths = cell(img_num, 1);
        output_cap_paths = cell(img_num, 1);
        needs_processing = false(img_num, 1);

        for kk = 1:img_num
            ii = selected(kk);

            output_name = sprintf( ...
                'gt_spatial%02d_depth%+04dum_img%04d.png', ...
                spatial_idx, depth, ii);

            if mod(ii,10) == 0
                gt_dir = processed_path_valgt;
                cap_dir = processed_path_valcap;
            else
                gt_dir = processed_path_gt;
                cap_dir = processed_path_cap;
            end

            output_gt_paths{kk} = ...
                fullfile(gt_dir, output_name);

            output_cap_paths{kk} = ...
                fullfile(cap_dir, output_name);

            needs_processing(kk) = ...
                ~resume_existing || ...
                ~isfile(output_gt_paths{kk}) || ...
                ~isfile(output_cap_paths{kk});
        end

        work_indices = find(needs_processing);
        already_present = img_num - numel(work_indices);

        %% Process independent images in parallel
        % Each worker receives its own source image, generates
        % its simulated measurement, and saves the image pair.
        %
        % The local function is defined at the end of this file.

        num_work = numel(work_indices);
        result = zeros(num_work, 1, 'uint8');

        if use_parallel
            parfor work_idx = 1:num_work

                kk = work_indices(work_idx);
                ii = selected(kk);

                % Deterministic augmentation per sample.
                seed = double(spatial_idx)*10000000 + ...
                    double(find(allowed_depth_um == depth, 1))*100000 + double(ii);

                result(work_idx) = simulate_one_image( ...
                    source_paths{kk}, ...
                    output_gt_paths{kk}, ...
                    output_cap_paths{kk}, ...
                    psf_pad, ...
                    crop_y_idx, crop_x_idx, ...
                    sensRes_y, sensRes_x, ...
                    ii, seed);
            end
        else
            for work_idx = 1:num_work

                kk = work_indices(work_idx);
                ii = selected(kk);

                seed = double(spatial_idx)*10000000 + ...
                    double(find(allowed_depth_um == depth, 1))*100000 + double(ii);

                result(work_idx) = simulate_one_image( ...
                    source_paths{kk}, ...
                    output_gt_paths{kk}, ...
                    output_cap_paths{kk}, ...
                    psf_pad, ...
                    crop_y_idx, crop_x_idx, ...
                    sensRes_y, sensRes_x, ...
                    ii, seed);
            end
        end

        generated = sum(result == 1);
        empty = sum(result == 0);

        total_generated = total_generated + generated;
        total_skipped = total_skipped + already_present;
        total_empty = total_empty + empty;

        fprintf(['Spatial %02d/25 | Depth %+4d um ', ...
            '| New %d | Existing %d | Empty %d | %.1f s\n'], ...
            spatial_idx, depth, generated, ...
            already_present, empty, toc(t_start));
    end
end

%% Final summary
fprintf('\n============================================\n');
fprintf('Finished in %.1f seconds\n', toc(t_start));
fprintf('New pairs: %d\n', total_generated);
fprintf('Existing pairs: %d\n', total_skipped);
fprintf('Empty measurements: %d\n', total_empty);
fprintf('============================================\n');

%% ============================================================
% LOCAL FUNCTION
%% ============================================================
function success = simulate_one_image( ...
    file_name, output_gt, output_cap, ...
    psf_pad, ...
    crop_y_idx, crop_x_idx, ...
    sensRes_y, sensRes_x, ...
    ii, seed)

    success = uint8(0);

    % Per-sample random stream, independent of parfor order.
    stream = RandStream('mt19937ar', 'Seed', seed);

    %% Load image
    im_raw = im2double(imread(file_name));

    if size(im_raw,3) == 3
        im_raw = rgb2gray(im_raw);
    end

    %% Preserve original crop logic
    start_col = randi(stream, [1,162], 1, 1);

    if size(im_raw,1) >= 1944 && ...
       size(im_raw,2) >= start_col+1943

        im_raw = im_raw(1:1944, ...
            start_col:start_col+1943);

    elseif size(im_raw,1) >= 972 && ...
           size(im_raw,2) >= start_col+971

        im_raw = im_raw(1:972, ...
            start_col:start_col+971);
    end

    %% Resize and augment
    im = imresize(im_raw, [sensRes_y, sensRes_x]);

    if randi(stream, [1,2], 1, 1) == 1
        im = flipud(im);
    end

    if randi(stream, [1,2], 1, 1) == 1
        im = fliplr(im);
    end

    %% Noise rules
    if mod(ii,10) == 0
        stdev = 0.005;
    elseif mod(ii,5) == 0
        stdev = 0.03;
    elseif mod(ii,3) == 0
        stdev = 0.01;
    else
        stdev = 0.015;
    end

    %% Original double-precision spatial convolution
    measurement = conv2(psf_pad, im, 'same');

    %% Measurement normalization
    measurement_max = max(measurement(:));

    if measurement_max <= eps
        return;
    end

    measurement = measurement / measurement_max;

    %% Add independent Gaussian noise
    noise = stdev * randn(stream, ...
        sensRes_y, sensRes_x);

    measurement = double(measurement) + noise;
    measurement = min(max(measurement, 0), 1);

    %% Extract the original 320 x 320 output
    measure_save = measurement(crop_y_idx, crop_x_idx);
    im_save = im(crop_y_idx, crop_x_idx);

    %% Write paired PNGs
    imwrite(im2uint8(im_save), output_gt);
    imwrite(im2uint8(measure_save), output_cap);

    success = uint8(1);
end

