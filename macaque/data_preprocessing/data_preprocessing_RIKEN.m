%
% DESCRIPTIONS:
%   Preprocessing code for the RIKEN Neurotycho food-tracking datasets.
%   The datasets include monkeys A, B, C and K1. Raw ECoG channels are
%   stored separately and are merged, filtered, conditionally resampled to
%   1 kHz, and common-average referenced. The contralateral wrist position
%   is corrected to body-centred coordinates and synchronized to ECoG.
%   All original ECoG channels are retained.
%
% DEPENDENCE:
%   FieldTrip toolbox: fieldtrip-20230926
%
% REFERENCE:
%   [1] Chao ZC, Nagasaka Y, Fujii N. Long-term asynchronous decoding of
%       arm motion using electrocorticographic signals in monkeys. Front
%       Neuroeng. 2010;3:3.
%   [2] Shimoda K, Nagasaka Y, Chao ZC, Fujii N. Decoding continuous
%       three-dimensional hand trajectories from epidural ECoG signals in
%       Japanese macaques. J Neural Eng. 2012;9:036015.
%

close all
clear

zipDir = '../data/RIKEN_monkey/raw';
% Keep the legacy 0.15-200 Hz files untouched.  All decoders can derive
% their model-specific bands from this common causal 0.1-450 Hz source.
outputDir = '../data/RIKEN_monkey/data_preprocessed_wideband';
fieldtripPath = '../external/fieldtrip';
monkeys = {'A', 'B', 'C', 'K1'};
forceOverwrite = false;

addpath(fieldtripPath);
ft_defaults;

% Find the MAT archives; paired CSV archives are not processed.
zipFiles = dir(fullfile(zipDir, '*.zip'));
sessions = discover_sessions(zipFiles, monkeys);

if ~isfolder(outputDir)
    mkdir(outputDir);
end

% Process and save each recording session separately.
fprintf('Found %d MAT session archives.\n', numel(sessions));
for iSession = 1:numel(sessions)
    info = sessions(iSession);
    outputName = sprintf('%s_%s_S%d_1k.mat', ...
        info.monkey, info.date, info.sessionNumber);
    outputPath = fullfile(outputDir, outputName);

    fprintf('[%d/%d] %s\n', iSession, numel(sessions), outputName);
    if isfile(outputPath) && ~forceOverwrite
        fprintf('  Skipped (already exists).\n');
        continue;
    end

    % Extract only one session at a time to limit disk usage.
    workDir = tempname;
    mkdir(workDir);
    cleanupWorkDir = onCleanup(@() remove_temp_folder(workDir));

    unzip(info.zipPath, workDir);
    sessionDir = find_session_folder(workDir);
    [ecog, wrist_trajectory, time] = ...
        load_preprocessing_data_RIKEN(sessionDir, info.monkey);

    % Save decoder inputs plus enough provenance to reject incompatible
    % narrow-band files in models that require frequencies above 200 Hz.
    fs = 1000;
    preprocessing_band_hz = [0.1, 450];
    preprocessing_notch_hz = 50:50:450;
    preprocessing_filter_direction = 'onepass-causal';
    save(outputPath, 'ecog', 'wrist_trajectory', 'time', 'fs', ...
        'preprocessing_band_hz', 'preprocessing_notch_hz', ...
        'preprocessing_filter_direction', '-v7.3');
    fprintf('  Saved %d channels and %d synchronized samples.\n', ...
        size(ecog, 1), numel(time));

    clear cleanupWorkDir;
end


function sessions = discover_sessions(zipFiles, selectedMonkeys)
% Extract monkey, date and session number from each MAT ZIP filename.
sessions = struct('zipPath', {}, 'date', {}, ...
    'sessionNumber', {}, 'monkey', {});
selectedMonkeys = upper(string(selectedMonkeys));

for i = 1:numel(zipFiles)
    fileName = zipFiles(i).name;
    if isempty(regexpi(fileName, '_mat_ECoG\d+-Motion\d+\.zip$', 'once'))
        continue;
    end

    dateSession = regexp(fileName, ...
        '^(?<date>\d{8})S(?<session>\d+)_', 'names', 'once');
    monkeyToken = regexp(fileName, ...
        '_(?<monkey>K1|A|B|C)_', 'names', 'once', 'ignorecase');
    monkey = upper(monkeyToken.monkey);
    if ~ismember(string(monkey), selectedMonkeys)
        continue;
    end

    sessions(end + 1).zipPath = fullfile(zipFiles(i).folder, fileName); %#ok<AGROW>
    sessions(end).date = dateSession.date;
    sessions(end).sessionNumber = str2double(dateSession.session);
    sessions(end).monkey = monkey;
end

if isempty(sessions)
    return;
end

% Keep a deterministic monkey/date/session processing order.
monkeyOrder = containers.Map({'A', 'B', 'C', 'K1'}, 1:4);
sortKey = zeros(numel(sessions), 3);
for i = 1:numel(sessions)
    sortKey(i, :) = [monkeyOrder(sessions(i).monkey), ...
        str2double(sessions(i).date), sessions(i).sessionNumber];
end
[~, order] = sortrows(sortKey, [1, 2, 3]);
sessions = sessions(order);
end


function sessionDir = find_session_folder(workDir)
% Locate the extracted data folder and ignore macOS metadata folders.
timeFiles = dir(fullfile(workDir, '**', 'ECoG_time.mat'));
folders = strrep({timeFiles.folder}, '\', '/');
timeFiles(contains(folders, '/__MACOSX/')) = [];
sessionDir = timeFiles(1).folder;
end


function remove_temp_folder(workDir)
% Remove the extracted session after it has been saved.
if isfolder(workDir)
    rmdir(workDir, 's');
end
end
