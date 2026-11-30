function [Train_Feture, Test_Feture, ...
          Train_Motion_X, Train_Motion_Y, Train_Motion_Z, ...
          Test_Motion_X, Test_Motion_Y, Test_Motion_Z] = ...
    extract_riemannian_features(trainPSD, testPSD, trainMotion, testMotion)
%EXTRACT_RIEMANNIAN_FEATURES Fit normalization/reference on training only.

if ndims(trainPSD) ~= 3 || ndims(testPSD) ~= 3
    error('trainPSD and testPSD must be channels-by-bands-by-windows.');
end
[nChannel, nBand, nTrain] = size(trainPSD);
[testChannels, testBands, nTest] = size(testPSD);
if testChannels ~= nChannel || testBands ~= nBand
    error('Training and test PSD arrays must use the same channels/bands.');
end
if size(trainMotion, 1) ~= nTrain || size(trainMotion, 2) ~= 3
    error('trainMotion must be nTrainWindows-by-3.');
end
if size(testMotion, 1) ~= nTest || size(testMotion, 2) ~= 3
    error('testMotion must be nTestWindows-by-3.');
end
if any(~isfinite(trainPSD(:))) || any(~isfinite(testPSD(:))) || ...
        any(~isfinite(trainMotion(:))) || any(~isfinite(testMotion(:)))
    error('Feature and motion arrays must be finite.');
end

Train_data = permute(double(trainPSD), [2 1 3]);
Test_data = permute(double(testPSD), [2 1 3]);

meanFreq = zeros(nBand, 1);
stdFreq = zeros(nBand, 1);
for frequency = 1:nBand
    trainingValues = reshape(Train_data(frequency, :, :), [], 1);
    meanFreq(frequency) = mean(trainingValues);
    stdFreq(frequency) = std(trainingValues);
end
if any(~isfinite(stdFreq)) || any(stdFreq <= eps)
    error('At least one training frequency band has invalid variance.');
end

nTrain_data = zeros(size(Train_data));
nTest_data = zeros(size(Test_data));
for frequency = 1:nBand
    nTrain_data(frequency, :, :) = ...
        (Train_data(frequency, :, :) - meanFreq(frequency)) ./ stdFreq(frequency);
    nTest_data(frequency, :, :) = ...
        (Test_data(frequency, :, :) - meanFreq(frequency)) ./ stdFreq(frequency);
end

COV_train = covariances(nTrain_data, 'shcov');
COV_test = covariances(nTest_data, 'shcov');
Cov_mean_train = mean_covariances(COV_train, 'riemann');
TS_train = Tangent_space(COV_train, Cov_mean_train).';
TS_test = Tangent_space(COV_test, Cov_mean_train).';

Train_spectral = reshape( ...
    permute(nTrain_data, [3 1 2]), nTrain, nBand * nChannel);
Test_spectral = reshape( ...
    permute(nTest_data, [3 1 2]), nTest, nBand * nChannel);
Train_Feture = [Train_spectral, TS_train].';
Test_Feture = [Test_spectral, TS_test].';

Train_Motion_X = trainMotion(:, 1);
Train_Motion_Y = trainMotion(:, 2);
Train_Motion_Z = trainMotion(:, 3);
Test_Motion_X = testMotion(:, 1);
Test_Motion_Y = testMotion(:, 2);
Test_Motion_Z = testMotion(:, 3);
end
