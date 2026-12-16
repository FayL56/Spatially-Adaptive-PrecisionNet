% GENERATE_TRAINING_DATA_FULL
% Run this saved script from MATLAB (Image Processing Toolbox required).
% Defaults: every retained spatial position and EVERY depth layer saved in
% processed_real_psfs_center/mat_selected, and all source images.
% Set test_mode=true for the first 20 sources (still across every PSF layer).
% Outputs: matching 8-bit grayscale 320-by-320 PNG capture/ground-truth pairs
% in train_capture_select, train_groundtruth_select, val_capture_select,
% and val_groundtruth_select under training_root below.
% dataset_metadata.csv links completed pairs to their original sensor PSF
% coordinates (MATLAB 1-based pixels: X=column, Y=row) and 1-based grid IDs.
% Coordinates label the PSF field position; PNGs remain single-channel.
% DepthLayer is the original 1-based calibration index in -200:50:200 um.
% SelectedStackLayer is the 1-based slice index in the selected MAT stack.
% Sensor coordinates come from that slice's center_x/center_y, before crop
% centering, and are checked against the original center_diagnostics.csv.
% Every tenth source is validation at ALL positions/depths, preventing the
% same source image from appearing in both splits. Noise and augmentation
% match the previous generator; Gaussian noise is synthetic, not calibrated.
% Existing complete pairs are skipped. Use a fresh training_root after any
% changes to sources, PSFs, or simulation settings to avoid mixing datasets.
% At the current 22 retained positions, 167 layers and 2436 sources, a full
% run produces up to 406812 pairs (813624 PNG files).

clear;
clc;

%% ============================================================
%  FAST REAL-PSF TRAINING DATA GENERATION
%  ELEC576 project: current centered calibration PSFs x source images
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
forward_model_dir = fileparts(script_dir); % ELEC576_project/forwardModel
project_dir = fileparts(forward_model_dir);
workspace_dir = fileparts(project_dir);

% Reuse the existing source images without copying or changing them.
% Change raw_path here if a different source dataset is desired.
raw_path = fullfile(workspace_dir, 'forwardModel', 'selected_data_withusaf');
psf_parent_dir = fullfile(script_dir, 'processed_real_psfs_center');
psf_dir = fullfile(psf_parent_dir, 'mat_selected');

% Keep this project's generated data separate from previous experiments.
training_root = fullfile(forward_model_dir, 'Training_Data', ...
    'ELEC576_realPSF_center_full_coordinate');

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

% Discover current spatial stacks; position numbering may have gaps.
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
% Use the physical depth labels saved by prepare_real_psfs_center.m.
allowed_depth_um = -200:50:200;

% Read the original full-sensor positions, before PSF crop centering.
coordinate_path = fullfile(psf_parent_dir, 'center_diagnostics.csv');
if ~isfile(coordinate_path)
    error('PSF coordinate file not found: %s', coordinate_path);
end
coordinates = readtable(coordinate_path);
required_columns = {'Position', 'Depth_um', 'ExpectedX', 'ExpectedY', ...
    'DetectedX', 'DetectedY'};
if ~all(ismember(required_columns, coordinates.Properties.VariableNames))
    error('Missing coordinate columns in: %s', coordinate_path);
end
grid_x = sort(unique(coordinates.ExpectedX));
grid_y = sort(unique(coordinates.ExpectedY));

selected_layer_count = 0;
for spatial_idx = spatial_positions
    psf_name = fullfile(psf_dir, sprintf('psf_depth_%02d.mat', spatial_idx));
    psf_data = load(psf_name, 'psfs', 'depth_um', 'center_x', 'center_y');
    if ~all(isfield(psf_data, {'psfs', 'depth_um', 'center_x', 'center_y'}))
        error('Missing psfs, depth_um, center_x or center_y: %s', psf_name);
    end
    depths = double(psf_data.depth_um(:).');
    if size(psf_data.psfs,1) ~= psf_crop_size || ...
       size(psf_data.psfs,2) ~= psf_crop_size || ...
       isempty(depths) || size(psf_data.psfs,3) ~= numel(depths) || ...
       any(~ismember(depths, allowed_depth_um)) || ...
       any(diff(depths) <= 0)
        error('Invalid selected PSF dimensions or depth labels: %s', psf_name);
    end
    centers_x = double(psf_data.center_x(:).');
    centers_y = double(psf_data.center_y(:).');
    if numel(centers_x) ~= numel(depths) || ...
            numel(centers_y) ~= numel(depths) || ...
            any(~isfinite([centers_x, centers_y])) || ...
            any([centers_x, centers_y] < 1)
        error('Invalid original sensor coordinates: %s', psf_name);
    end
    for layer_idx = 1:numel(depths)
        requested_depth = depths(layer_idx);
        coordinate_rows = coordinates.Position == spatial_idx & ...
            coordinates.Depth_um == requested_depth;
        if nnz(coordinate_rows) ~= 1 || ...
                any(~isfinite(coordinates{coordinate_rows, required_columns}), 'all')
            error('Missing, duplicate or invalid coordinates: spatial %d, depth %g.', ...
                spatial_idx, requested_depth);
        end
        if abs(coordinates.DetectedX(coordinate_rows) - centers_x(layer_idx)) > 1e-6 || ...
                abs(coordinates.DetectedY(coordinate_rows) - centers_y(layer_idx)) > 1e-6
            error('MAT/CSV coordinate mismatch: spatial %d, depth %g.', ...
                spatial_idx, requested_depth);
        end
    end
    selected_layer_count = selected_layer_count + numel(depths);
end

%% Run controls
test_mode = false;
test_image_count = 20;

resume_existing = true;

% Set false to run serially. Fall back automatically if the toolbox is absent.
use_parallel = true;
if use_parallel && (~license('test', 'Distrib_Computing_Toolbox') || ...
        isempty(ver('parallel')))
    fprintf('Parallel Computing Toolbox unavailable; using serial processing.\n');
    use_parallel = false;
end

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
metadata_parts = cell(selected_layer_count, 1);
metadata_part_index = 0;
metadata_path = fullfile(training_root, 'dataset_metadata.csv');

fprintf('\n============================================\n');
fprintf('Real PSF simulation\n');
fprintf('Spatial positions: %d\n', numel(spatial_positions));
fprintf('Selected spatial/depth PSFs: %d\n', selected_layer_count);
fprintf('Source images: %d\n', img_num);
fprintf('Expected pairs: %d\n', total_pairs);
fprintf('Output folder: %s\n', training_root);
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
    psf_data = load(psf_name, 'psfs', 'depth_um', 'center_x', 'center_y');

    if ~isfield(psf_data, 'psfs')
        error('Missing psfs variable: %s', psf_name);
    end

    psfs = psf_data.psfs;

    if size(psfs,1) ~= psf_crop_size || ...
       size(psfs,2) ~= psf_crop_size
        error('Unexpected PSF dimensions in %s', psf_name);
    end

    % Process every retained layer. Original and selected indices can differ.
    depth_um = double(psf_data.depth_um(:).');
    centers_x = double(psf_data.center_x(:).');
    centers_y = double(psf_data.center_y(:).');

    for depth_idx = 1:numel(depth_um)

        depth = depth_um(depth_idx);
        original_depth_layer = find(allowed_depth_um == depth, 1);
        coordinate = coordinates(coordinates.Position == spatial_idx & ...
            coordinates.Depth_um == depth, :);
        grid_row = find(grid_y == coordinate.ExpectedY, 1);
        grid_column = find(grid_x == coordinate.ExpectedX, 1);

        %% Validate the loaded PSF and pad as in the original conv2 method
        psf = double(psfs(:,:,depth_idx));
        psf(psf < 0) = 0;

        psf_energy = sum(psf(:));

        if any(~isfinite(psf(:))) || psf_energy <= eps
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
        output_names = strings(img_num, 1);
        split_names = strings(img_num, 1);
        relative_gt_paths = strings(img_num, 1);
        relative_cap_paths = strings(img_num, 1);

        for kk = 1:img_num
            ii = selected(kk);

            output_name = sprintf( ...
                'gt_spatial%02d_layer%02d_depth%+04dum_img%04d.png', ...
                spatial_idx, original_depth_layer, depth, ii);

            if mod(ii,10) == 0
                gt_dir = processed_path_valgt;
                cap_dir = processed_path_valcap;
                split_names(kk) = "val";
            else
                gt_dir = processed_path_gt;
                cap_dir = processed_path_cap;
                split_names(kk) = "train";
            end
            output_names(kk) = string(output_name);
            [~, gt_folder] = fileparts(gt_dir);
            [~, cap_folder] = fileparts(cap_dir);
            relative_gt_paths(kk) = string(fullfile(gt_folder, output_name));
            relative_cap_paths(kk) = string(fullfile(cap_folder, output_name));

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

        % Include both resumed pairs and newly written pairs; omit empty
        % measurements. Metadata writing stays outside parfor.
        completed = ~needs_processing;
        completed(work_indices) = result == 1;
        layer_metadata = table(output_names, split_names, ...
            string({files(selected).name}).', ...
            relative_cap_paths, relative_gt_paths, ...
            repmat(spatial_idx, img_num, 1), ...
            repmat(grid_row, img_num, 1), repmat(grid_column, img_num, 1), ...
            repmat(centers_x(depth_idx), img_num, 1), ...
            repmat(centers_y(depth_idx), img_num, 1), ...
            repmat(depth, img_num, 1), ...
            repmat(original_depth_layer, img_num, 1), ...
            repmat(depth_idx, img_num, 1), ...
            repmat(string(sprintf('psf_depth_%02d.mat', spatial_idx)), img_num, 1), ...
            'VariableNames', {'Filename', 'Split', 'SourceFilename', ...
            'CapturePath', 'GroundTruthPath', 'PSF_ID', 'GridRow', ...
            'GridColumn', 'SensorX_px', 'SensorY_px', 'Depth_um', ...
            'DepthLayer', 'SelectedStackLayer', 'PSFFile'});
        metadata_part_index = metadata_part_index + 1;
        metadata_parts{metadata_part_index} = layer_metadata(completed, :);

        fprintf(['Spatial %02d | Depth %+4d um ', ...
            '| New %d | Existing %d | Empty %d | %.1f s\n'], ...
            spatial_idx, depth, generated, ...
            already_present, empty, toc(t_start));
    end
end

% Rebuild rather than append, so rerunning with resume does not duplicate
% metadata rows. Relative image paths are resolved against training_root.
dataset_metadata = vertcat(metadata_parts{1:metadata_part_index});
writetable(dataset_metadata, metadata_path);

%% Final summary
fprintf('\n============================================\n');
fprintf('Finished in %.1f seconds\n', toc(t_start));
fprintf('New pairs: %d\n', total_generated);
fprintf('Existing pairs: %d\n', total_skipped);
fprintf('Empty measurements: %d\n', total_empty);
fprintf('Metadata rows: %d\n', height(dataset_metadata));
fprintf('Coordinate metadata: %s\n', metadata_path);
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

