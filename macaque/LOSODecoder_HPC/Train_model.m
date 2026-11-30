function [netLSTMX, netLSTMY, netLSTMZ] = Train_model( ...
    Train_Feature, Train_Motion_X, Train_Motion_Y, Train_Motion_Z, ...
    executionEnvironment)
%TRAIN_MODEL Train the original three independent causal RMN-LSTM-LSTMs.
%   LOSO supplies one cell sequence per source session; architecture and all
%   optimization settings remain independent of the other neural decoders.

if nargin < 5 || isempty(executionEnvironment)
    executionEnvironment = 'gpu';
end
if iscell(Train_Feature)
    numFeatures = size(Train_Feature{1}, 1);
else
    numFeatures = size(Train_Feature, 1);
    Train_Motion_X = Train_Motion_X';
    Train_Motion_Y = Train_Motion_Y';
    Train_Motion_Z = Train_Motion_Z';
end

layers = [ ...
    sequenceInputLayer(numFeatures)
    lstmLayer(100, 'OutputMode', 'sequence')
    lstmLayer(50, 'OutputMode', 'sequence')
    lstmLayer(20, 'OutputMode', 'sequence')
    fullyConnectedLayer(1)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs', 500, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 0.001, ...
    'GradientThreshold', 1, ...
    'ExecutionEnvironment', executionEnvironment, ...
    'Verbose', false, ...
    'Plots', 'none');

netLSTMX = trainNetwork(Train_Feature, Train_Motion_X, layers, options);
netLSTMY = trainNetwork(Train_Feature, Train_Motion_Y, layers, options);
netLSTMZ = trainNetwork(Train_Feature, Train_Motion_Z, layers, options);
end
