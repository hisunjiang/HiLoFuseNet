function [filteredcar_ECoG, Wrist, time] = ...
    load_preprocessing_data_RIKEN(sessionDir, monkey)
%
% DESCRIPTIONS:
%   Load and preprocess one RIKEN food-tracking session. Raw ECoG channels
%   are merged, wide-band filtered, conditionally resampled to 1 kHz, and referenced
%   using CAR. The wrist contralateral to the implanted hemisphere is
%   transformed to body-centred coordinates and interpolated to the final
%   ECoG timestamps.
%
% DEPENDENCE:
%   FieldTrip toolbox: fieldtrip-20230926
%

% load ECoG and motion timestamps
E = load(fullfile(sessionDir, 'ECoG_time.mat'));
M = load(fullfile(sessionDir, 'Motion.mat'));

E_time = double(E.ECoGTime(:));
M_time = double(M.MotionTime(:));
marker = marker_map(monkey);

% load the shoulder markers and contralateral wrist marker
LSHO = clean_marker(M.MotionData{marker.LSHO});
RSHO = clean_marker(M.MotionData{marker.RSHO});
reachingWrist = clean_marker(M.MotionData{marker.Wrist});

% correct the wrist origin to the midpoint between both shoulders
bodyCenteredWrist = reachingWrist - (LSHO + RSHO) / 2;

% retain the first 900 seconds shared by ECoG and motion
idx_E = E_time >= 0 & E_time <= 900 & ...
    E_time >= M_time(1) & E_time <= M_time(end);
time = E_time(idx_E);

% load, numerically sort and merge all original ECoG channels
channelFiles = dir(fullfile(sessionDir, 'ECoG_ch*.mat'));
channelNumbers = arrayfun( ...
    @(x) sscanf(x.name, 'ECoG_ch%d.mat'), channelFiles);
[channelNumbers, order] = sort(channelNumbers);
channelFiles = channelFiles(order);

rawECoG = zeros(numel(channelFiles), numel(time));
for iChannel = 1:numel(channelFiles)
    channelData = load(fullfile( ...
        channelFiles(iChannel).folder, channelFiles(iChannel).name));
    variableName = sprintf('ECoGData_ch%d', channelNumbers(iChannel));
    signal = double(channelData.(variableName));
    rawECoG(iChannel, :) = signal(idx_E);
end

% construct a FieldTrip raw-data structure
sourceFs = 1 / median(diff(E_time));
data = [];
data.trial = {rawECoG};
data.time = {time.'};
data.label = arrayfun(@(x) sprintf('ch%d', x), ...
    channelNumbers, 'UniformOutput', false).';
data.fsample = sourceFs;
data.sampleinfo = [1, numel(time)];

% Common causal preprocessing.  Preserve all frequencies required by both
% the HGA/LFS decoders (up to 200 Hz) and RMN AR bands (up to 400 Hz).
lineNoise = (50:50:450).';
cfg = [];
cfg.bsfilter = 'yes';
cfg.bsfreq = [lineNoise - 0.5, lineNoise + 0.5];
cfg.bsfilttype = 'but';
cfg.bsfiltord = 3;
cfg.bsfiltdir = 'onepass';
cfg.bpfilter = 'yes';
cfg.bpfreq = [0.1, 450];
cfg.bpfilttype = 'but';
cfg.bpfiltord = 3;
cfg.bpfiltdir = 'onepass';
data = ft_preprocessing(cfg, data);

% standardize fixed sample windows across monkeys and sessions
% A/C are about 1017.25 Hz; B/K1 are already about 1000 Hz.
if abs(sourceFs - 1000) > 0.5
    cfg = [];
    cfg.resamplefs = 1000;
    cfg.detrend = 'no';
    data = ft_resampledata(cfg, data);
end

% CAR using every original ECoG channel
filteredcar_ECoG = ft_preproc_rereference( ...
    double(data.trial{1}), 'all', 'avg');
time = double(data.time{1}(:));

% interpolate the corrected wrist onto the final ECoG timestamps
Wrist = interp1(M_time, bodyCenteredWrist, time, 'linear');
Wrist = fillmissing(Wrist, 'linear', 1, 'EndValues', 'nearest');
if any(~isfinite(Wrist(:)))
    error('Wrist trajectory still contains non-finite values after interpolation.');
end
end


function marker = clean_marker(marker)
% Replace missing marker samples by linear interpolation.
marker = double(marker);
marker(all(marker == 0, 2), :) = NaN;
marker = fillmissing(marker, 'linear', 1, 'EndValues', 'nearest');
end


function marker = marker_map(monkey)
% Select the motion marker contralateral to the electrode implant.
switch upper(monkey)
    case 'A'
        % Right-hemisphere implant: use the left wrist.
        marker = struct('LSHO', 1, 'RSHO', 5, 'Wrist', 3);
    case {'B', 'C', 'K1'}
        % Left-hemisphere implant: use the right wrist.
        marker = struct('LSHO', 1, 'RSHO', 4, 'Wrist', 6);
end
end
