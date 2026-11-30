function result = run_loso_pipeline(heldOutFile, dataRoot, outputDir, covarianceToolboxDir)
%RUN_LOSO_PIPELINE Train one RMN-LSTM-LSTM leave-one-session-out fold.
%   One invocation holds out one complete session. For every remaining
%   session from the same monkey is used in full for training. RMN keeps its own
%   three-axis network architecture and fixed 500-epoch training strategy.

scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);

if nargin < 1 || isempty(heldOutFile)
    heldOutFile = getenv('HELD_OUT_FILE');
end
if nargin < 2 || isempty(dataRoot)
    dataRoot = getenv('DATA_ROOT');
end
if nargin < 3 || isempty(outputDir)
    outputDir = getenv('OUTPUT_DIR');
end
if nargin < 4 || isempty(covarianceToolboxDir)
    covarianceToolboxDir = getenv('COVARIANCE_TOOLBOX');
end
if isempty(heldOutFile)
    error('Set HELD_OUT_FILE or pass a held-out session filename/stem.');
end

heldOutFile = char(heldOutFile);
if isempty(dataRoot) && isfile(heldOutFile)
    dataRoot = fileparts(heldOutFile);
end
if isempty(dataRoot)
    error('Set DATA_ROOT or pass the directory containing all sessions.');
end
if isempty(outputDir)
    outputDir = fullfile(scriptDir, 'results', 'loso');
end
if isempty(covarianceToolboxDir)
    covarianceToolboxDir = fullfile(fileparts(scriptDir), ...
        'WithinSessionDecoder', 'covariancetoolbox-master');
end

dataRoot = char(dataRoot);
outputDir = char(outputDir);
covarianceToolboxDir = char(covarianceToolboxDir);
if ~isfolder(dataRoot)
    error('Data root does not exist: %s', dataRoot);
end
if ~isfolder(covarianceToolboxDir)
    error('Covariance toolbox does not exist: %s', covarianceToolboxDir);
end
addpath(genpath(covarianceToolboxDir));
if ~isfolder(outputDir)
    [created, message] = mkdir(outputDir);
    if ~created
        error('Could not create output directory %s: %s', outputDir, message);
    end
end

% FieldTrip can shadow the Signal Processing Toolbox buffer used by pmcov.
activeBuffer = which('buffer');
if contains(activeBuffer, 'fieldtrip', 'IgnoreCase', true)
    rmpath(fileparts(activeBuffer));
    clear buffer;
end
activeBuffer = which('buffer');
if isempty(activeBuffer) || contains(activeBuffer, 'fieldtrip', 'IgnoreCase', true)
    error('Could not activate the Signal Processing Toolbox buffer function.');
end

executionEnvironment = lower(char(getenv('MATLAB_EXECUTION_ENVIRONMENT')));
if isempty(executionEnvironment)
    executionEnvironment = 'gpu';
end
if ~ismember(executionEnvironment, {'gpu', 'cpu', 'auto'})
    error('MATLAB_EXECUTION_ENVIRONMENT must be gpu, cpu, or auto.');
end

requiredFunctions = {'ar_spectral_FetureExtraction', ...
    'extract_riemannian_features', 'Train_model', 'Evaluations', ...
    'covariances', 'mean_covariances', 'Tangent_space', 'pmcov'};
for index = 1:numel(requiredFunctions)
    if exist(requiredFunctions{index}, 'file') ~= 2
        error('Required function "%s" was not found.', requiredFunctions{index});
    end
end

predictionRate = 10;
spectralWindow = 1.0;
randomSeed = 0;
rng(randomSeed, 'twister');

heldOutPath = resolve_held_out(heldOutFile, dataRoot);
[~, heldOutName] = fileparts(heldOutPath);
monkey = monkey_from_session(heldOutName);
sessionFiles = discover_sessions(dataRoot, monkey);
expectedCount = expected_session_count(monkey);
if numel(sessionFiles) ~= expectedCount
    error('%s: expected %d sessions, found %d.', ...
        monkey, expectedCount, numel(sessionFiles));
end
sessionNames = cellfun(@(path) file_stem(path), sessionFiles, ...
    'UniformOutput', false);
heldOutIndex = find(strcmp(sessionNames, heldOutName));
if numel(heldOutIndex) ~= 1
    error('Expected one inventory match for held-out session %s.', heldOutName);
end
sourceFiles = sessionFiles;
sourceFiles(heldOutIndex) = [];
sourceSessions = sessionNames;
sourceSessions(heldOutIndex) = [];

fprintf('LOSO fold: monkey=%s, held out=%s, source sessions=%d\n', ...
    monkey, heldOutName, numel(sourceFiles));
fprintf('Source protocol: complete source sessions for training.\n');
fprintf('Held-out protocol: complete session test.\n');
fprintf('Training environment: %s\n', executionEnvironment);
if strcmp(executionEnvironment, 'gpu')
    gpuInfo = gpuDevice;
    fprintf('GPU: %s; available memory %.2f GB\n', ...
        gpuInfo.Name, gpuInfo.AvailableMemory / 1024^3);
end

% Fit wrist normalization on all pooled source-session samples only. Population
% standard deviation intentionally matches NumPy's default in the NN LOSO code.
targetCount = 0;
targetSum = zeros(1, 3);
targetSquareSum = zeros(1, 3);
for sessionIndex = 1:numel(sourceFiles)
    targetSession = load_target_session(sourceFiles{sessionIndex});
    values = targetSession.wrist;
    targetCount = targetCount + size(values, 1);
    targetSum = targetSum + sum(values, 1);
    targetSquareSum = targetSquareSum + sum(values .^ 2, 1);
end
targetMean = targetSum / targetCount;
targetStd = sqrt(max(targetSquareSum / targetCount - targetMean .^ 2, 0));
if any(~isfinite(targetStd)) || any(targetStd <= 1e-6)
    error('Pooled source-training wrist standard deviation is invalid.');
end

% Extract each source sequence independently so LSTM state never crosses a
% recording boundary.
trainPSD = cell(numel(sourceFiles), 1);
trainMotion = cell(numel(sourceFiles), 1);
sourceTrainWindows = zeros(numel(sourceFiles), 1);
referenceFs = [];
referenceChannels = [];
for sessionIndex = 1:numel(sourceFiles)
    fprintf('Source %d/%d: %s\n', sessionIndex, ...
        numel(sourceFiles), sourceSessions{sessionIndex});
    session = load_full_session(sourceFiles{sessionIndex});
    [referenceFs, referenceChannels] = validate_layout( ...
        session, monkey, referenceFs, referenceChannels);
    wristNormalized = (session.wrist - targetMean) ./ targetStd;
    [trainPSD{sessionIndex}, labelIndices] = ...
        ar_spectral_FetureExtraction(session.ecog, ...
        session.fs, predictionRate, spectralWindow);
    trainMotion{sessionIndex} = wristNormalized(labelIndices, :);
    sourceTrainWindows(sessionIndex) = numel(labelIndices);
    clear session wristNormalized labelIndices;
end

fprintf('Held-out test: %s\n', heldOutName);
testSession = load_full_session(heldOutPath);
validate_layout(testSession, monkey, referenceFs, referenceChannels);
testWristNormalized = (testSession.wrist - targetMean) ./ targetStd;
[testPSD, testLabelIndices] = ar_spectral_FetureExtraction( ...
    testSession.ecog, testSession.fs, predictionRate, spectralWindow);
testMotion = testWristNormalized(testLabelIndices, :);

fprintf('Fitting source-only RMN transforms.\n');
[Train_Feature, Test_Feature, Train_X, Train_Y, Train_Z, ...
    Test_X, Test_Y, Test_Z, transform] = ...
    extract_riemannian_features(trainPSD, testPSD, trainMotion, testMotion);
clear trainPSD testPSD trainMotion testMotion;

fprintf('Training the three original RMN-LSTM-LSTM axis models.\n');
[netLSTMX, netLSTMY, netLSTMZ] = Train_model( ...
    Train_Feature, Train_X, Train_Y, Train_Z, executionEnvironment);

fprintf('Predicting the complete held-out session.\n');
X_pred = to_col_vector(predict(netLSTMX, Test_Feature, ...
    'ExecutionEnvironment', executionEnvironment));
Y_pred = to_col_vector(predict(netLSTMY, Test_Feature, ...
    'ExecutionEnvironment', executionEnvironment));
Z_pred = to_col_vector(predict(netLSTMZ, Test_Feature, ...
    'ExecutionEnvironment', executionEnvironment));
Test_X = Test_X(:);
Test_Y = Test_Y(:);
Test_Z = Test_Z(:);

[MAE_X, MSE_X, RMSE_X, NRMSE_X, R_X, Rsq_X] = Evaluations(Test_X, X_pred);
[MAE_Y, MSE_Y, RMSE_Y, NRMSE_Y, R_Y, Rsq_Y] = Evaluations(Test_Y, Y_pred);
[MAE_Z, MSE_Z, RMSE_Z, NRMSE_Z, R_Z, Rsq_Z] = Evaluations(Test_Z, Z_pred);
trueNormalized = [Test_X, Test_Y, Test_Z];
predNormalized = [X_pred, Y_pred, Z_pred];
trajectoryTrue = trueNormalized .* targetStd + targetMean;
trajectoryPred = predNormalized .* targetStd + targetMean;

result = struct();
result.R = [R_X, R_Y, R_Z];
result.NRMSE = [NRMSE_X, NRMSE_Y, NRMSE_Z];
result.MAE = [MAE_X, MAE_Y, MAE_Z];
result.MSE = [MSE_X, MSE_Y, MSE_Z];
result.RMSE = [RMSE_X, RMSE_Y, RMSE_Z];
result.Rsq = [Rsq_X, Rsq_Y, Rsq_Z];
result.heldOutSession = heldOutName;
result.sourceSessions = sourceSessions;

% Keep the compact result schema compatible with regression_loso_nn.py.
session_names = {heldOutName};
correlations = result.R;
nrmse = result.NRMSE;
source_sessions = sourceSessions;
source_window_counts = sourceTrainWindows;
target_mean = targetMean;
target_std = targetStd;

resultsFile = fullfile(outputDir, sprintf( ...
    'Monkey_RMN_LSTM_LSTM_mse_seed%d_win%.1f_LOSO_%s.mat', ...
    randomSeed, spectralWindow, heldOutName));
fprintf('Pearson R (X/Y/Z): %.6f %.6f %.6f\n', correlations);
fprintf('NRMSE (X/Y/Z): %.6f %.6f %.6f\n', nrmse);
fprintf('Saving one-fold result: %s\n', resultsFile);
savedResult = struct();
savedResult.session_names = session_names;
savedResult.correlations = correlations;
savedResult.true = trajectoryTrue;
savedResult.pred = trajectoryPred;
savedResult.source_sessions = source_sessions;
savedResult.source_window_counts = source_window_counts;
savedResult.nrmse = nrmse;
savedResult.target_mean = target_mean;
savedResult.target_std = target_std;
save(resultsFile, '-struct', 'savedResult', '-v7.3');
fprintf('LOSO fold completed successfully.\n');
end


function heldOutPath = resolve_held_out(value, dataRoot)
if isfile(value)
    heldOutPath = char(value);
    return;
end
[~, stem, extension] = fileparts(value);
if isempty(extension)
    extension = '.mat';
end
heldOutPath = fullfile(dataRoot, [stem, extension]);
if ~isfile(heldOutPath)
    error('Held-out session does not exist: %s', heldOutPath);
end
end


function files = discover_sessions(dataRoot, monkey)
listing = dir(fullfile(dataRoot, sprintf('%s_*_1k.mat', monkey)));
[~, order] = sort({listing.name});
listing = listing(order);
files = arrayfun(@(item) fullfile(item.folder, item.name), ...
    listing, 'UniformOutput', false);
end


function monkey = monkey_from_session(sessionName)
token = regexp(sessionName, '^(K1|A|B|C)_', 'tokens', 'once');
if isempty(token)
    error('Cannot infer monkey from session name: %s', sessionName);
end
monkey = token{1};
end


function count = expected_session_count(monkey)
switch monkey
    case 'A'
        count = 5;
    case {'B', 'C'}
        count = 10;
    case 'K1'
        count = 3;
    otherwise
        error('Unsupported monkey: %s', monkey);
end
end


function count = expected_channel_count(monkey)
if strcmp(monkey, 'A')
    count = 32;
else
    count = 64;
end
end


function stem = file_stem(path)
[~, stem] = fileparts(path);
end


function session = load_target_session(path)
loaded = load(path, 'wrist_trajectory', 'fs');
if ~isfield(loaded, 'wrist_trajectory') || ~isfield(loaded, 'fs')
    error('%s is missing wrist_trajectory or fs.', path);
end
session.wrist = orient_wrist(double(loaded.wrist_trajectory));
session.wrist = repair_wrist(session.wrist, path);
session.fs = double(loaded.fs);
if ~isscalar(session.fs) || ~isfinite(session.fs) || session.fs <= 0
    error('%s contains an invalid fs.', path);
end
end


function session = load_full_session(path)
loaded = load(path, 'ecog', 'wrist_trajectory', 'time', 'fs', ...
    'preprocessing_band_hz');
required = {'ecog', 'wrist_trajectory', 'fs', 'preprocessing_band_hz'};
for index = 1:numel(required)
    if ~isfield(loaded, required{index})
        error('%s is missing required field %s.', path, required{index});
    end
end
session.ecog = double(loaded.ecog);
session.wrist = double(loaded.wrist_trajectory);
if isfield(loaded, 'time')
    nTime = numel(loaded.time);
    if size(session.ecog, 1) == nTime && size(session.ecog, 2) ~= nTime
        session.ecog = session.ecog.';
    end
    if size(session.wrist, 2) == nTime && size(session.wrist, 1) == 3
        session.wrist = session.wrist.';
    end
else
    if size(session.ecog, 1) > size(session.ecog, 2)
        session.ecog = session.ecog.';
    end
    session.wrist = orient_wrist(session.wrist);
end
session.wrist = orient_wrist(session.wrist);
session.wrist = repair_wrist(session.wrist, path);
session.fs = double(loaded.fs);
session.preprocessingBand = double(loaded.preprocessing_band_hz(:));
if size(session.ecog, 2) ~= size(session.wrist, 1)
    error('%s has mismatched ECoG and wrist sample counts.', path);
end
if any(~isfinite(session.ecog(:)))
    error('%s contains non-finite ECoG values.', path);
end
if numel(session.preprocessingBand) ~= 2 || ...
        session.preprocessingBand(1) > 0.3 || ...
        session.preprocessingBand(2) < 400
    error('%s does not contain the required 0.3-400 Hz source band.', path);
end
end


function wrist = orient_wrist(wrist)
if size(wrist, 1) == 3 && size(wrist, 2) ~= 3
    wrist = wrist.';
end
if size(wrist, 2) ~= 3
    error('wrist_trajectory must be samples-by-3.');
end
end


function wrist = repair_wrist(wrist, path)
sampleIndex = (1:size(wrist, 1)).';
for axis = 1:3
    valid = isfinite(wrist(:, axis));
    if all(valid)
        continue;
    end
    if nnz(valid) < 2
        error('%s wrist axis %d has fewer than two finite samples.', path, axis);
    end
    wrist(~valid, axis) = interp1(sampleIndex(valid), wrist(valid, axis), ...
        sampleIndex(~valid), 'linear', 'extrap');
    firstValid = find(valid, 1, 'first');
    lastValid = find(valid, 1, 'last');
    wrist(1:firstValid - 1, axis) = wrist(firstValid, axis);
    wrist(lastValid + 1:end, axis) = wrist(lastValid, axis);
    warning('%s: interpolated %d non-finite wrist samples on axis %d.', ...
        path, nnz(~valid), axis);
end
end


function [referenceFs, referenceChannels] = validate_layout( ...
        session, monkey, referenceFs, referenceChannels)
channels = size(session.ecog, 1);
if session.fs ~= 1000 || channels ~= expected_channel_count(monkey)
    error('%s sessions must use 1000 Hz and %d channels.', ...
        monkey, expected_channel_count(monkey));
end
if isempty(referenceFs)
    referenceFs = session.fs;
    referenceChannels = channels;
elseif session.fs ~= referenceFs || channels ~= referenceChannels
    error('Recording layout differs among %s sessions.', monkey);
end
end


function vector = to_col_vector(values)
if iscell(values)
    values = cell2mat(values);
end
values = squeeze(values);
if isrow(values)
    values = values.';
end
vector = values;
end
