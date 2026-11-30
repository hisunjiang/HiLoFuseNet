function result = run_pipeline_hpc(sessionFile, outputDir, covarianceToolboxDir)
%RUN_PIPELINE_HPC Batch-safe ECoG AR/Riemannian/LSTM decoding pipeline.
%   Optional arguments override the SESSION_FILE, OUTPUT_DIR and
%   COVARIANCE_TOOLBOX environment variables set by submit.slurm.

scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);

if nargin < 1 || isempty(sessionFile)
    sessionFile = getenv('SESSION_FILE');
end
if nargin < 2 || isempty(outputDir)
    outputDir = getenv('OUTPUT_DIR');
end
if nargin < 3 || isempty(covarianceToolboxDir)
    covarianceToolboxDir = getenv('COVARIANCE_TOOLBOX');
end

if isempty(sessionFile)
    error(['No input session was specified. Set SESSION_FILE or pass the ' ...
        'session path to run_pipeline_hpc.']);
end
if isempty(outputDir)
    outputDir = fullfile(scriptDir, 'results');
end
if isempty(covarianceToolboxDir)
    covarianceToolboxDir = ...
        '../external/covariancetoolbox';
end

sessionFile = char(sessionFile);
outputDir = char(outputDir);
covarianceToolboxDir = char(covarianceToolboxDir);

if ~isfolder(covarianceToolboxDir)
    error('Covariance toolbox directory does not exist: %s', ...
        covarianceToolboxDir);
end
addpath(genpath(covarianceToolboxDir));

if ~isfolder(outputDir)
    [created, message] = mkdir(outputDir);
    if ~created
        error('Could not create output directory %s: %s', outputDir, message);
    end
end

% FieldTrip's realtime buffer MEX can shadow the Signal Processing Toolbox
% buffer used internally by pmcov/corrmtx. This decoder does not use it.
activeBuffer = which('buffer');
if contains(activeBuffer, 'fieldtrip', 'IgnoreCase', true)
    rmpath(fileparts(activeBuffer));
    clear buffer;
end
activeBuffer = which('buffer');
if isempty(activeBuffer) || contains(activeBuffer, 'fieldtrip', 'IgnoreCase', true)
    error('Could not activate the Signal Processing Toolbox buffer function.');
end

executionEnvironment = getenv('MATLAB_EXECUTION_ENVIRONMENT');
if isempty(executionEnvironment)
    executionEnvironment = 'gpu';
end
executionEnvironment = lower(char(executionEnvironment));
if ~ismember(executionEnvironment, {'gpu', 'cpu', 'auto'})
    error('MATLAB_EXECUTION_ENVIRONMENT must be gpu, cpu, or auto.');
end

trainDuration = 600;
testDuration = 300;
predictionRate = 10;
spectralWindow = 1.0;
randomSeed = 0;
rng(randomSeed, 'twister');

fprintf('Host: %s\n', getenv('HOSTNAME'));
fprintf('SLURM job ID: %s\n', getenv('SLURM_JOB_ID'));
fprintf('Session: %s\n', sessionFile);
fprintf('Output directory: %s\n', outputDir);
fprintf('Covariance toolbox: %s\n', covarianceToolboxDir);
fprintf('Using buffer function: %s\n', activeBuffer);
fprintf('Training execution environment: %s\n', executionEnvironment);

if strcmp(executionEnvironment, 'gpu')
    gpuInfo = gpuDevice;
    fprintf('GPU: %s; compute capability: %s; available memory: %.2f GB\n', ...
        gpuInfo.Name, gpuInfo.ComputeCapability, ...
        gpuInfo.AvailableMemory / 1024^3);
end

requiredFunctions = {'ar_spectral_FetureExtraction', ...
    'extract_riemannian_features', 'Train_model', 'Evaluations', ...
    'covariances', 'mean_covariances', 'Tangent_space', 'pmcov'};
for functionIndex = 1:numel(requiredFunctions)
    if exist(requiredFunctions{functionIndex}, 'file') ~= 2
        error('Required function "%s" was not found on the MATLAB path.', ...
            requiredFunctions{functionIndex});
    end
end

try
    if ~isfile(sessionFile)
        error('Session file does not exist: %s', sessionFile);
    end

    fprintf('Loading the common preprocessed wide-band session...\n');
    session = load(sessionFile, 'ecog', 'wrist_trajectory', 'time', 'fs', ...
        'preprocessing_band_hz', 'preprocessing_notch_hz', ...
        'preprocessing_filter_direction');

    requiredFields = {'ecog', 'wrist_trajectory', 'time', 'fs', ...
        'preprocessing_band_hz', 'preprocessing_filter_direction'};
    for fieldIndex = 1:numel(requiredFields)
        if ~isfield(session, requiredFields{fieldIndex})
            error('Session file is missing required field "%s".', ...
                requiredFields{fieldIndex});
        end
    end

    ecog = double(session.ecog);
    wrist = double(session.wrist_trajectory);
    time = double(session.time(:));
    fs = double(session.fs);

    if size(ecog, 1) == numel(time) && size(ecog, 2) ~= numel(time)
        ecog = ecog.';
    end
    if size(wrist, 1) == 3 && size(wrist, 2) == numel(time)
        wrist = wrist.';
    end

    if ~isscalar(fs) || ~isfinite(fs) || fs <= 0
        error('fs must be a positive finite scalar.');
    end
    if size(ecog, 2) ~= numel(time)
        error('ECoG/time mismatch: %d samples versus %d timestamps.', ...
            size(ecog, 2), numel(time));
    end
    if size(wrist, 1) ~= numel(time) || size(wrist, 2) ~= 3
        error('wrist_trajectory must be time-by-3 and synchronized to ECoG.');
    end
    if any(~isfinite(ecog(:))) || any(~isfinite(wrist(:))) || ...
            any(~isfinite(time)) || any(diff(time) <= 0)
        error('Session arrays must be finite and time must be increasing.');
    end

    sourceBand = double(session.preprocessing_band_hz(:));
    if numel(sourceBand) ~= 2 || sourceBand(1) > 0.3 || sourceBand(2) < 400
        error('RMN requires a common source covering 0.3-400 Hz.');
    end
    filterDirection = string(session.preprocessing_filter_direction(:).');
    if ~contains(lower(filterDirection), 'causal')
        error('Expected a causal common-preprocessing source.');
    end

    fprintf('Loaded %d channels x %d samples at %.6g Hz.\n', ...
        size(ecog, 1), size(ecog, 2), fs);

    recordingStart = time(1);
    trainBoundary = recordingStart + trainDuration;
    testBoundary = trainBoundary + testDuration;
    trainMask = time < trainBoundary;
    testMask = time >= trainBoundary & time <= testBoundary;

    if ~any(trainMask) || ~any(testMask)
        error('The session does not cover the requested 600/300 second split.');
    end
    if find(trainMask, 1, 'last') + 1 ~= find(testMask, 1, 'first')
        error('Training and test samples are not contiguous at the boundary.');
    end

    trainECoG = ecog(:, trainMask);
    testECoG = ecog(:, testMask);
    trainWrist = wrist(trainMask, :);
    testWrist = wrist(testMask, :);

    wristMean = mean(trainWrist, 1);
    wristStd = std(trainWrist, 0, 1);
    if any(~isfinite(wristStd)) || any(wristStd <= eps)
        error('Training wrist trajectory has an invalid standard deviation.');
    end
    trainWrist = (trainWrist - wristMean) ./ wristStd;
    testWrist = (testWrist - wristMean) ./ wristStd;

    fprintf('Split samples: train=%d, test=%d.\n', ...
        size(trainECoG, 2), size(testECoG, 2));

    fprintf('Extracting training AR spectral features...\n');
    [trainPSD, trainLabelIndices] = ar_spectral_FetureExtraction( ...
        trainECoG, fs, predictionRate, spectralWindow);
    fprintf('Extracting test AR spectral features...\n');
    [testPSD, testLabelIndices] = ar_spectral_FetureExtraction( ...
        testECoG, fs, predictionRate, spectralWindow);

    trainMotion = trainWrist(trainLabelIndices, :);
    testMotion = testWrist(testLabelIndices, :);

    fprintf('Extracting train-fitted Riemannian features...\n');
    [Train_Feture, Test_Feture, ...
        Train_Motion_X, Train_Motion_Y, Train_Motion_Z, ...
        Test_Motion_X, Test_Motion_Y, Test_Motion_Z] = ...
        extract_riemannian_features(trainPSD, testPSD, trainMotion, testMotion);

    fprintf('Training LSTM models for X, Y and Z...\n');
    [netLSTMX, netLSTMY, netLSTMZ] = Train_model( ...
        Train_Feture, Train_Motion_X, Train_Motion_Y, Train_Motion_Z, ...
        executionEnvironment);

    fprintf('Predicting on the held-out test segment...\n');
    X_pred = to_col_vector(predict(netLSTMX, Test_Feture, ...
        'ExecutionEnvironment', executionEnvironment));
    Y_pred = to_col_vector(predict(netLSTMY, Test_Feture, ...
        'ExecutionEnvironment', executionEnvironment));
    Z_pred = to_col_vector(predict(netLSTMZ, Test_Feture, ...
        'ExecutionEnvironment', executionEnvironment));

    Test_Motion_X = Test_Motion_X(:);
    Test_Motion_Y = Test_Motion_Y(:);
    Test_Motion_Z = Test_Motion_Z(:);

    [MAE_X, MSE_X, RMSE_X, NRMSE_X, R_X, R_squar_X] = ...
        Evaluations(Test_Motion_X, X_pred);
    [MAE_Y, MSE_Y, RMSE_Y, NRMSE_Y, R_Y, R_squar_Y] = ...
        Evaluations(Test_Motion_Y, Y_pred);
    [MAE_Z, MSE_Z, RMSE_Z, NRMSE_Z, R_Z, R_squar_Z] = ...
        Evaluations(Test_Motion_Z, Z_pred);

    result = struct();
    result.R = [R_X, R_Y, R_Z];
    result.NRMSE = [NRMSE_X, NRMSE_Y, NRMSE_Z];
    result.MAE = [MAE_X, MAE_Y, MAE_Z];
    result.MSE = [MSE_X, MSE_Y, MSE_Z];
    result.RMSE = [RMSE_X, RMSE_Y, RMSE_Z];
    result.Rsq = [R_squar_X, R_squar_Y, R_squar_Z];
    result.sessionFile = sessionFile;

    fprintf('Performance summary, columns X/Y/Z:\n');
    fprintf('Pearson R: %.6f %.6f %.6f\n', result.R);
    fprintf('NRMSE:     %.6f %.6f %.6f\n', result.NRMSE);
    fprintf('MAE:       %.6f %.6f %.6f\n', result.MAE);

    [~, sessionName] = fileparts(sessionFile);
    jobId = getenv('SLURM_JOB_ID');
    if isempty(jobId)
        jobId = datestr(now, 'yyyymmdd_HHMMSS');
    end
    resultsFile = fullfile(outputDir, sprintf( ...
        'Monkey_RMN_LSTM_LSTM_%s.mat', sessionName));
    fprintf('Saving results to %s\n', resultsFile);
    save(resultsFile, 'netLSTMX', 'netLSTMY', 'netLSTMZ', ...
        'result', 'X_pred', 'Y_pred', 'Z_pred', ...
        'Test_Motion_X', 'Test_Motion_Y', 'Test_Motion_Z', ...
         '-v7.3');

    fprintf('Pipeline finished successfully.\n');
catch exception
    fprintf(2, 'Pipeline failed: %s\n', exception.message);
    for stackIndex = 1:numel(exception.stack)
        fprintf(2, '  %s (line %d)\n', ...
            exception.stack(stackIndex).name, ...
            exception.stack(stackIndex).line);
    end
    rethrow(exception);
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
