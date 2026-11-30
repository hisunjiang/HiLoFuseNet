function [pxx_log_bnd, labelIndices] = ...
    ar_spectral_FetureExtraction(ecog, fs, predictionRate, windowSeconds)
%AR_SPECTRAL_FETUREEXTRACTION Extract causal modified-covariance AR power.
%   ECOG is channels-by-samples. Train and test must be passed separately.

if nargin < 3 || isempty(predictionRate)
    predictionRate = 10;
end
if nargin < 4 || isempty(windowSeconds)
    windowSeconds = 1.0;
end
if ~ismatrix(ecog) || isempty(ecog) || any(~isfinite(ecog(:)))
    error('ecog must be a finite, non-empty channels-by-samples matrix.');
end
if ~isscalar(fs) || ~isfinite(fs) || fs <= 0
    error('fs must be a positive finite scalar.');
end

bands = [0.3 4; 4 8; 8 14; 14 20; 20 30; ...
         30 60; 60 90; 90 120; 120 200; 200 400];
orderpmcov = 20;
nFFT = 1024;
windowSamples = round(windowSeconds * fs);
stepSamples = round(fs / predictionRate);

if bands(end, 2) >= fs / 2
    error('The %.1f Hz upper band must be below Nyquist (%.3f Hz).', ...
        bands(end, 2), fs / 2);
end
if windowSamples <= orderpmcov || size(ecog, 2) <= windowSamples
    error('The ECoG segment is too short for the requested AR window.');
end

startIndices = 1:stepSamples:(size(ecog, 2) - windowSamples);
labelIndices = startIndices + windowSamples;
nWindows = numel(startIndices);
nChannels = size(ecog, 1);
nBands = size(bands, 1);
pxx_log_bnd = zeros(nChannels, nBands, nWindows, 'double');

for window = 1:nWindows
    if mod(window, 1000) == 0
        fprintf('  Processing AR window %d/%d\n', window, nWindows);
    end
    firstSample = startIndices(window);
    lastSample = firstSample + windowSamples - 1;
    signalWindow = ecog(:, firstSample:lastSample);

    for channel = 1:nChannels
        [pxx, frequencies] = pmcov( ...
            signalWindow(channel, :), orderpmcov, nFFT, fs);
        for bandIndex = 1:nBands
            inBand = frequencies >= bands(bandIndex, 1) & ...
                frequencies <= bands(bandIndex, 2);
            if ~any(inBand)
                error('No FFT bins fall in band %.1f-%.1f Hz.', ...
                    bands(bandIndex, 1), bands(bandIndex, 2));
            end
            bandPower = mean(pxx(inBand));
            pxx_log_bnd(channel, bandIndex, window) = ...
                log(max(bandPower, realmin('double')));
        end
    end
end
end
