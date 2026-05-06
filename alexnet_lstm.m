clear; clc; close all;
parallel.gpu.enableCUDAForwardCompatibility(true)
h5Root = "C:/Users/JUN-PC/Downloads/SoliData/dsp";

useChannel = 0;
maxSeqLength = 40;

files = dir(fullfile(h5Root, "**", "*.h5"));

if isempty(files)
    error("No .h5 files found. Check h5Root path.");
end

fprintf("Found %d H5 files.\n", numel(files));

%% =========================
%  2. Load pretrained AlexNet
% =========================
net = alexnet;
inputSize = net.Layers(1).InputSize;  % [227 227 3]

% Feature layer: fc7 is common for transfer learning
featureLayer = "fc7";
featureDim = 4096;

%% =========================
%  3. Convert H5 sequences to CNN feature sequences
% =========================
X = {};
Y = [];

for i = 1:numel(files)
    h5Path = fullfile(files(i).folder, files(i).name);

    try
        [seqFeatures, label] = extractSoliAlexNetFeatureSequence( ...
            h5Path, useChannel, net, featureLayer, inputSize, maxSeqLength);

        X{end+1, 1} = seqFeatures; %#ok<SAGROW>
        Y(end+1, 1) = label;       %#ok<SAGROW>

        if mod(i, 50) == 0
            fprintf("Processed %d / %d files\n", i, numel(files));
        end

    catch ME
        warning("Skipped file: %s\nReason: %s", h5Path, ME.message);
    end
end

Y = categorical(Y);

fprintf("Valid sequences: %d\n", numel(X));
fprintf("Number of classes: %d\n", numel(categories(Y)));

%% =========================
%  4. Train / validation split
% =========================
rng(0);

numSamples = numel(X);
idx = randperm(numSamples);

trainRatio = 0.8;
numTrain = round(trainRatio * numSamples);

idxTrain = idx(1:numTrain);
idxVal = idx(numTrain+1:end);

XTrain = X(idxTrain);
YTrain = Y(idxTrain);

XVal = X(idxVal);
YVal = Y(idxVal);

%% =========================
%  5. Define LSTM classifier
% =========================
numClasses = numel(categories(YTrain));

layers = [
    sequenceInputLayer(featureDim, "Name", "sequence_input")

    lstmLayer(256, "OutputMode", "last", "Name", "lstm")

    dropoutLayer(0.5, "Name", "dropout")

    fullyConnectedLayer(numClasses, "Name", "fc")
    softmaxLayer("Name", "softmax")
    classificationLayer("Name", "classification")
];

%% =========================
%  6. Training options
% =========================
options = trainingOptions("adam", ...
    "MaxEpochs", 30, ...
    "MiniBatchSize", 16, ...
    "InitialLearnRate", 1e-4, ...
    "GradientThreshold", 1, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XVal, YVal}, ...
    "ValidationFrequency", 20, ...
    "Verbose", true, ...
    "Plots", "training-progress");

%% =========================
%  7. Train network
% =========================
trainedNet = trainNetwork(XTrain, YTrain, layers, options);

%% =========================
%  8. Evaluate
% =========================
YPred = classify(trainedNet, XVal, "MiniBatchSize", 16);
acc = mean(YPred == YVal);

fprintf("Validation Accuracy: %.2f %%\n", acc * 100);

figure;
confusionchart(YVal, YPred);
title("Soli Gesture Classification: AlexNet + LSTM");

save("soli_alexnet_lstm_model.mat", ...
    "trainedNet", "useChannel", "maxSeqLength", "featureLayer", "inputSize");