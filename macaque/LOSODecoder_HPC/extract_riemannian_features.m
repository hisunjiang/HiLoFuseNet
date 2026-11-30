function [Train_Feature, Test_Feature, Train_X, Train_Y, Train_Z, ...
          Test_X, Test_Y, Test_Z, transform] = ...
    extract_riemannian_features(trainPSD, testPSD, trainMotion, testMotion)
%EXTRACT_RIEMANNIAN_FEATURES Fit pooled source transforms and retain sessions.
%   TRAINPSD and TRAINMOTION are one cell per source session. Returning cell
%   sequences prevents recurrent state from crossing recording boundaries.

if ~iscell(trainPSD) || ~iscell(trainMotion) || isempty(trainPSD) || ...
        numel(trainPSD) ~= numel(trainMotion)
    error('Training PSD and motion inputs must be equal non-empty cell arrays.');
end
trainPSD = trainPSD(:);
trainMotion = trainMotion(:);
[nChannel, nBand, ~] = size(trainPSD{1});
pooledPSD = cat(3, trainPSD{:});
pooledData = permute(double(pooledPSD), [2 1 3]);

% Preserve the original RMN frequency normalization and reference estimate.
meanFreq = zeros(nBand, 1);
stdFreq = zeros(nBand, 1);
for frequency = 1:nBand
    values = reshape(pooledData(frequency, :, :), [], 1);
    meanFreq(frequency) = mean(values);
    stdFreq(frequency) = std(values);
end
if any(~isfinite(stdFreq)) || any(stdFreq <= eps)
    error('At least one source-training frequency band has invalid variance.');
end

normalizedPooled = normalize_bands(pooledData, meanFreq, stdFreq);
pooledCovariance = covariances(normalizedPooled, 'shcov');
referenceCovariance = mean_covariances(pooledCovariance, 'riemann');

Train_Feature = cell(size(trainPSD));
Train_X = cell(size(trainPSD));
Train_Y = cell(size(trainPSD));
Train_Z = cell(size(trainPSD));
for session = 1:numel(trainPSD)
    if size(trainPSD{session}, 1) ~= nChannel || ...
            size(trainPSD{session}, 2) ~= nBand
        error('Source sessions must use identical channels and bands.');
    end
    nWindows = size(trainPSD{session}, 3);
    if ~isequal(size(trainMotion{session}), [nWindows, 3])
        error('Each source motion array must be windows-by-3.');
    end
    Train_Feature{session} = transform_psd( ...
        trainPSD{session}, meanFreq, stdFreq, referenceCovariance);
    Train_X{session} = trainMotion{session}(:, 1).';
    Train_Y{session} = trainMotion{session}(:, 2).';
    Train_Z{session} = trainMotion{session}(:, 3).';
end

if size(testPSD, 1) ~= nChannel || size(testPSD, 2) ~= nBand || ...
        ~isequal(size(testMotion), [size(testPSD, 3), 3])
    error('Held-out PSD/motion dimensions do not match source sessions.');
end
Test_Feature = transform_psd( ...
    testPSD, meanFreq, stdFreq, referenceCovariance);
Test_X = testMotion(:, 1);
Test_Y = testMotion(:, 2);
Test_Z = testMotion(:, 3);

transform.meanFreq = meanFreq;
transform.stdFreq = stdFreq;
transform.referenceCovariance = referenceCovariance;
end


function normalized = normalize_bands(data, meanFreq, stdFreq)
normalized = zeros(size(data));
for frequency = 1:size(data, 1)
    normalized(frequency, :, :) = ...
        (data(frequency, :, :) - meanFreq(frequency)) ./ stdFreq(frequency);
end
end


function features = transform_psd(psd, meanFreq, stdFreq, referenceCovariance)
[nChannel, nBand, nWindows] = size(psd);
data = permute(double(psd), [2 1 3]);
normalized = normalize_bands(data, meanFreq, stdFreq);
covariance = covariances(normalized, 'shcov');
tangent = Tangent_space(covariance, referenceCovariance).';
spectral = reshape( ...
    permute(normalized, [3 1 2]), nWindows, nBand * nChannel);
features = [spectral, tangent].';
end
