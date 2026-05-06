% ============================================================
% RPSmodel_GAP.m
%
% RPS CNN-LSTM transfer learning with Global Average Pooling
%
% Assumption:
%   loadRPSDataset.m
%   loadOneRPSH5.m
%   normalizeTo01.m
%   fixSequenceLength4D.m
%
% are available in the MATLAB path.
% ============================================================

clear; clc; close all;

parallel.gpu.enableCUDAForwardCompatibility(true);

% ============================================================
% Load RPS dataset
% ============================================================

dataDir = "C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset3";
targetT = 75;

[X, Y, filePaths] = loadRPSDataset(dataDir, targetT);

disp("Dataset loaded");
disp(numel(X));
tabulate(Y)

disp("Example sequence size:");
disp(size(X{1}));   % expected: 128 x 27 x 12 x 75

% ============================================================
% Remove idle class
% ============================================================

keepIdx = Y ~= categorical("idle");

X = X(keepIdx);
Y = Y(keepIdx);
filePaths = filePaths(keepIdx);

% category 정리
Y = removecats(Y);

disp("After removing idle:");
tabulate(Y)

disp("Example sequence size:");
disp(size(X{1}));

% ============================================================
% Train / Validation split
% ============================================================

rng(0);

classes = categories(Y);
trainIdx = false(numel(Y), 1);
valIdx = false(numel(Y), 1);

for i = 1:numel(classes)
    cls = classes{i};

    idxCls = find(Y == cls);
    idxCls = idxCls(randperm(numel(idxCls)));

    nTrain = floor(0.8 * numel(idxCls));

    trainIdx(idxCls(1:nTrain)) = true;
    valIdx(idxCls(nTrain+1:end)) = true;
end

XTrain = X(trainIdx);
YTrain = Y(trainIdx);

XVal = X(valIdx);
YVal = Y(valIdx);

trainFiles = filePaths(trainIdx);
valFiles = filePaths(valIdx);

disp("Train distribution");
tabulate(YTrain)

disp("Validation distribution");
tabulate(YVal)

% ============================================================
% Settings
% ============================================================

sourceModelFile = "soli_cnn_lstm_net.mat";

inputSizeRPS = [128 27 12];
hiddenUnits = 384;
numClasses = numel(categories(YTrain));

miniBatchSize = 32;
maxEpochs = 20;
initialLR = 1e-3;

% ============================================================
% Load source Soli model
% ============================================================

S = load(sourceModelFile, "net");
sourceNet = S.net;
sourceLgraph = layerGraph(sourceNet);

% ============================================================
% Build RPS target model with GAP
% ============================================================

layers = [
    sequenceInputLayer(inputSizeRPS, ...
        "Name", "input", ...
        "Normalization", "none")

    sequenceFoldingLayer("Name", "fold")

    % conv1 is newly initialized because input channel changes 4 -> 12
    convolution2dLayer(3, 16, ...
        "Padding", "same", ...
        "Name", "conv1")
    batchNormalizationLayer("Name", "bn1")
    reluLayer("Name", "relu1")

    % conv2 can be transferred
    convolution2dLayer(3, 32, ...
        "Padding", "same", ...
        "Name", "conv2")
    batchNormalizationLayer("Name", "bn2")
    reluLayer("Name", "relu2")
    maxPooling2dLayer(2, ...
        "Stride", 2, ...
        "Name", "pool2")

    % conv3 can be transferred
    convolution2dLayer(3, 64, ...
        "Padding", "same", ...
        "Name", "conv3")
    batchNormalizationLayer("Name", "bn3")
    reluLayer("Name", "relu3")
    maxPooling2dLayer(2, ...
        "Stride", 2, ...
        "Name", "pool3")
    convolution2dLayer(3, 64, "Padding", "same", "Name", "conv4")
    batchNormalizationLayer("Name", "bn4")
    reluLayer("Name", "relu4")
    maxPooling2dLayer(2, "Stride", 2, "Name", "pool4")
    % Important change:
    % RPS spatial size is larger than Soli.
    % GAP makes frame-level feature dimension independent of H and W.
    %globalAveragePooling2dLayer("Name", "gap")
    flattenLayer("Name", "flatten")

    sequenceUnfoldingLayer("Name", "unfold")

    % LSTM is newly initialized.
    % Source Soli model used flatten-based feature size, so LSTM transfer is not shape-compatible.
    lstmLayer(hiddenUnits, ...
        "OutputMode", "last", ...
        "Name", "lstm")

    dropoutLayer(0.3, "Name", "dropout")

    fullyConnectedLayer(64, ...
        "Name", "fc1")
    reluLayer("Name", "relu_fc")

    fullyConnectedLayer(numClasses, ...
        "Name", "fc_out")
    softmaxLayer("Name", "softmax")
    classificationLayer("Name", "classification")
];

targetLgraph = layerGraph(layers);
targetLgraph = connectLayers(targetLgraph, "fold/miniBatchSize", "unfold/miniBatchSize");

% ============================================================
% Transfer compatible layers
% ============================================================
%
% Transfer only convolution blocks whose shapes match:
%   conv2, bn2, conv3, bn3
%
% Do not transfer:
%   input: different input size
%   conv1: input channel mismatch, 4 -> 12
%   lstm: feature dimension changed because target model uses GAP
%   fc_out: class count changed, 12 -> 4
% ============================================================

transferLayerNames = [
    "conv2"
    %"bn2"
    "conv3"
    %"bn3"
];

for i = 1:numel(transferLayerNames)
    layerName = transferLayerNames(i);

    try
        srcLayer = findLayerByName(sourceLgraph, layerName);
        targetLgraph = replaceLayer(targetLgraph, layerName, srcLayer);

        fprintf("Transferred layer: %s\n", layerName);
    catch ME
        warning("Could not transfer layer %s. Reason: %s", layerName, ME.message);
    end
end


% ============================================================
% Freeze option
% ============================================================
%
% false 추천.
% Source Soli와 RPS 데이터 분포 차이가 크므로 fine-tuning 허용.
% ============================================================

freezeTransferred = false;

if freezeTransferred
    for i = 1:numel(transferLayerNames)
        layerName = transferLayerNames(i);
        targetLgraph = freezeLayer(targetLgraph, layerName);
    end
end

% ============================================================
% Check network
% ============================================================

analyzeNetwork(targetLgraph);

% ============================================================
% Training options
% ============================================================

options = trainingOptions("adam", ...
    "MaxEpochs", maxEpochs, ...
    "MiniBatchSize", miniBatchSize, ...
    "InitialLearnRate", initialLR, ...
    "LearnRateSchedule", "piecewise", ...
    "LearnRateDropFactor", 0.3, ...
    "LearnRateDropPeriod",15, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XVal, YVal}, ...
    "ValidationFrequency", 6, ...
    "ValidationPatience", 12, ...
    "Plots", "training-progress", ...
    "Verbose", true);

    %"OutputNetwork", "best-validation-loss", ...
% ============================================================
% Train
% ============================================================

rpsNet = trainNetwork(XTrain, YTrain, targetLgraph, options);

% ============================================================
% Evaluate
% ============================================================

YPred = classify(rpsNet, XVal, "MiniBatchSize", miniBatchSize);

acc = mean(YPred == YVal);
fprintf("RPS validation accuracy: %.2f%%\n", acc * 100);

figure;
confusionchart(YVal, YPred);
title("RPS CNN-LSTM Transfer Learning with GAP Confusion Matrix");

% ============================================================
% Class-wise accuracy
% ============================================================

classes = categories(YVal);

fprintf("\nClass-wise validation accuracy:\n");

for i = 1:numel(classes)
    cls = classes{i};
    idx = YVal == cls;

    if sum(idx) == 0
        fprintf("class %s: no validation samples\n", cls);
    else
        accCls = mean(YPred(idx) == YVal(idx));
        fprintf("class %-8s: %.2f%% (%d samples)\n", ...
            cls, accCls * 100, sum(idx));
    end
end

% ============================================================
% Print misclassified samples
% ============================================================

wrongIdx = find(YPred ~= YVal);

fprintf("\nMisclassified validation samples:\n");

for n = 1:numel(wrongIdx)
    i = wrongIdx(n);

    fprintf("valIdx=%d | true=%s | pred=%s | file=%s\n", ...
        i, string(YVal(i)), string(YPred(i)), valFiles(i));
end

% ============================================================
% Save
% ============================================================

classNames = categories(YTrain);
save("rps_cnn_lstm_transfer_net.mat", ...
    "rpsNet", "classNames", "acc", "YPred", "YVal", "valFiles");

fprintf("\nSaved: rps_cnn_lstm_transfer_gap_net.mat\n");

YPred = classify(rpsNet, XVal, "MiniBatchSize", miniBatchSize);

disp("Prediction distribution");
tabulate(YPred)

disp("True distribution");
tabulate(YVal)

scoresAll = predict(rpsNet, XVal, "MiniBatchSize", miniBatchSize);
disp("Mean class scores:");
disp(mean(scoresAll, 1))

% ============================================================
% Helper functions
% ============================================================

function layer = findLayerByName(lgraph, layerName)
    layers = lgraph.Layers;
    idx = find(arrayfun(@(L) strcmp(L.Name, layerName), layers), 1);

    if isempty(idx)
        error("Layer not found: %s", layerName);
    end

    layer = layers(idx);
end

function lgraph = freezeLayer(lgraph, layerName)
    layer = findLayerByName(lgraph, layerName);

    if isprop(layer, "WeightLearnRateFactor")
        layer.WeightLearnRateFactor = 0;
    end

    if isprop(layer, "BiasLearnRateFactor")
        layer.BiasLearnRateFactor = 0;
    end

    if isprop(layer, "ScaleLearnRateFactor")
        layer.ScaleLearnRateFactor = 0;
    end

    if isprop(layer, "OffsetLearnRateFactor")
        layer.OffsetLearnRateFactor = 0;
    end

    lgraph = replaceLayer(lgraph, layerName, layer);
end