% =========================================================================
% 3-Branch CNN + LSTM for RDM / RAM-El / RAM-Az
% MATLAB trainNetwork version
%
% Important:
% trainNetwork allows at most ONE sequenceInputLayer.
% Therefore, this script loads RDM, RAM-El, RAM-Az as one 3-channel
% sequence input [H W 3 T], then splits the channels AFTER sequenceFoldingLayer.
%
% Architecture:
% [H W 3 T] sequence input
%   -> sequenceFoldingLayer
%   -> slice channel 1 / 2 / 3
%   -> independent CNN branch for each modality
%   -> concatenate feature maps
%   -> sequenceUnfoldingLayer
%   -> flatten
%   -> LSTM
%   -> classifier
% =========================================================================

clear; clc; close all;

parallel.gpu.enableCUDAForwardCompatibility(true);
% =========================================================================
% 1. Dataset path / class folder setting
% =========================================================================
parentDir = 'C:\Users\JUN-PC\Downloads\ScissorMultiBranch_0506';

gestures = {'Rock', 'Paper', 'Scissor'};
branches = {'RockMultiBranch', 'PaperMultiBranch', 'ScissorMultiBranch'};

XAll = {};
YAll = {};

fprintf('디렉토리 탐색 및 RDM/RAM-El/RAM-Az 3채널 sequence 로드를 시작합니다...\n');

% =========================================================================
% 2. Pairing and loading
% =========================================================================
for i = 1:length(gestures)
    gestureName = gestures{i};
    branchName = branches{i};

    rdmDir   = fullfile(parentDir, branchName, [gestureName, 'RDM']);
    ramElDir = fullfile(parentDir, branchName, [gestureName, 'RAM-El']);
    ramAzDir = fullfile(parentDir, branchName, [gestureName, 'RAM-Az']);

    rdmFiles = dir(fullfile(rdmDir, '*.h5'));

    for f = 1:length(rdmFiles)
        rdmFileName = rdmFiles(f).name;

        ramElFileName = strrep(rdmFileName, '_RDM', '_RAM_El');
        ramAzFileName = strrep(rdmFileName, '_RDM', '_RAM_Az');

        pathRDM   = fullfile(rdmDir, rdmFileName);
        pathRAMEl = fullfile(ramElDir, ramElFileName);
        pathRAMAz = fullfile(ramAzDir, ramAzFileName);

        if isfile(pathRDM) && isfile(pathRAMEl) && isfile(pathRAMAz)
            try
                X = loadAndStack3Channel(pathRDM, pathRAMEl, pathRAMAz);
                XAll{end+1, 1} = X;
                YAll{end+1, 1} = gestureName;
            catch ME
                fprintf('오류 발생 파일 (%s): %s\n', rdmFileName, ME.message);
            end
        else
            fprintf('경고: 짝이 맞는 파일이 부족합니다. RDM 기준: %s\n', rdmFileName);
        end
    end

    fprintf('[%s] 데이터 로드 완료\n', gestureName);
end

numTotalFiles = length(XAll);
if numTotalFiles == 0
    error('로드된 데이터가 없습니다. parentDir 및 하위 폴더/파일명을 확인하세요.');
end

YAll = categorical(YAll);
numClasses = numel(categories(YAll));

fprintf('\n총 %d개의 3채널 sequence 데이터가 준비되었습니다.\n', numTotalFiles);

% =========================================================================
% 3. Shuffle and train/validation split
% =========================================================================
rng('default');
shuffleIdx = randperm(numTotalFiles);
XAll = XAll(shuffleIdx);
YAll = YAll(shuffleIdx);

trainRatio = 0.8;
numTrain = round(numTotalFiles * trainRatio);

XTrain = XAll(1:numTrain);
YTrain = YAll(1:numTrain);
XValidation = XAll(numTrain+1:end);
YValidation = YAll(numTrain+1:end);

% =========================================================================
% 4. One sequence input + internal 3-branch CNN + LSTM
% =========================================================================
sampleData = XTrain{1};
[h, w, c, ~] = size(sampleData);

if c ~= 3
    error('입력 채널 수가 3이 아닙니다. 현재 채널 수: %d', c);
end

inputSize = [h, w, c];
fprintf('네트워크 sequence 입력 형태: [%d x %d x %d x T]\n', h, w, c);

% One sequence input only
inputLayers = [
    sequenceInputLayer(inputSize, 'Name', 'input')
    sequenceFoldingLayer('Name', 'fold')
];

% Slice layers: folded output is [H W 3 N]
% channel 1: RDM, channel 2: RAM-El, channel 3: RAM-Az
sliceRDM = functionLayer(@(X) X(:,:,1,:), 'Name', 'slice_rdm');
sliceEl  = functionLayer(@(X) X(:,:,2,:), 'Name', 'slice_el');
sliceAz  = functionLayer(@(X) X(:,:,3,:), 'Name', 'slice_az');

rdmBranch = [
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'rdm_conv1')
    batchNormalizationLayer('Name', 'rdm_bn1')
    reluLayer('Name', 'rdm_relu1')

    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'rdm_conv2')
    batchNormalizationLayer('Name', 'rdm_bn2')
    reluLayer('Name', 'rdm_relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'rdm_pool2')
];

elBranch = [
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'el_conv1')
    batchNormalizationLayer('Name', 'el_bn1')
    reluLayer('Name', 'el_relu1')

    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'el_conv2')
    batchNormalizationLayer('Name', 'el_bn2')
    reluLayer('Name', 'el_relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'el_pool2')
];

azBranch = [
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'az_conv1')
    batchNormalizationLayer('Name', 'az_bn1')
    reluLayer('Name', 'az_relu1')

    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'az_conv2')
    batchNormalizationLayer('Name', 'az_bn2')
    reluLayer('Name', 'az_relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'az_pool2')
];

fusionAndTemporalLayers = [
    concatenationLayer(3, 3, 'Name', 'concat_features')
    sequenceUnfoldingLayer('Name', 'unfold')
    flattenLayer('Name', 'flatten')

    lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm')

    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'class_output')
];

lgraph = layerGraph();
lgraph = addLayers(lgraph, inputLayers);
lgraph = addLayers(lgraph, sliceRDM);
lgraph = addLayers(lgraph, sliceEl);
lgraph = addLayers(lgraph, sliceAz);
lgraph = addLayers(lgraph, rdmBranch);
lgraph = addLayers(lgraph, elBranch);
lgraph = addLayers(lgraph, azBranch);
lgraph = addLayers(lgraph, fusionAndTemporalLayers);

% Connect folded sequence to channel slices
lgraph = connectLayers(lgraph, 'fold/out', 'slice_rdm');
lgraph = connectLayers(lgraph, 'fold/out', 'slice_el');
lgraph = connectLayers(lgraph, 'fold/out', 'slice_az');

% Connect slices to branches
lgraph = connectLayers(lgraph, 'slice_rdm', 'rdm_conv1');
lgraph = connectLayers(lgraph, 'slice_el',  'el_conv1');
lgraph = connectLayers(lgraph, 'slice_az',  'az_conv1');

% Concatenate branch feature maps along channel dimension
lgraph = connectLayers(lgraph, 'rdm_pool2', 'concat_features/in1');
lgraph = connectLayers(lgraph, 'el_pool2',  'concat_features/in2');
lgraph = connectLayers(lgraph, 'az_pool2',  'concat_features/in3');

% Required miniBatchSize connection for folding/unfolding
lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');

% Optional: inspect graph before training
% analyzeNetwork(lgraph);

% =========================================================================
% 5. Training
% =========================================================================
options = trainingOptions('adam', ...
    'MaxEpochs', 60, ...
    'MiniBatchSize', 14, ...
    'InitialLearnRate', 0.001, ...
    'SequencePaddingDirection', 'left', ...
    "LearnRateSchedule", "piecewise", ...
    "LearnRateDropFactor", 0.3, ...
    "LearnRateDropPeriod",15, ...
    "Shuffle", "every-epoch", ...
    'ValidationData', {XValidation, YValidation}, ...
    'ValidationFrequency', 30, ...
    'Plots', 'training-progress', ...
    'Verbose', true);

fprintf('🚀 One sequenceInput 기반 3-Branch CNN + LSTM 모델 학습 시작...\n');
net = trainNetwork(XTrain, YTrain, lgraph, options);

% =========================================================================
% 6. Validation
% =========================================================================
fprintf('채점을 진행합니다...\n');
YPred = classify(net, XValidation, 'SequencePaddingDirection', 'left');

accuracy = sum(YPred == YValidation) / numel(YValidation);

fprintf('\n======================================\n');
fprintf('🏆 3-Branch CNN-LSTM 검증 정확도: %.2f%%\n', accuracy * 100);
fprintf('======================================\n');

figure('Name', '가위바위보 3-Branch CNN-LSTM 분류 결과');
confusionchart(YValidation, YPred, ...
    'Title', '3-Branch CNN-LSTM: RDM + RAM-El + RAM-Az', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

% =========================================================================
% Local functions
% =========================================================================
function X_stacked = loadAndStack3Channel(pathRDM, pathEl, pathAz)
    datasetRDM = '/tensor_rdm';
    datasetEl  = '/tensor_ram_el';
    datasetAz  = '/tensor_ram_az';

    rdm = single(h5read(pathRDM, datasetRDM));
    el  = single(h5read(pathEl, datasetEl));
    az  = single(h5read(pathAz, datasetAz));

    rdm = normalizeMinMax(rdm);
    el  = normalizeMinMax(el);
    az  = normalizeMinMax(az);

    rdm = ensure4D(rdm);
    el  = ensure4D(el);
    az  = ensure4D(az);

    if size(rdm, 1) ~= size(el, 1) || size(rdm, 1) ~= size(az, 1) || ...
       size(rdm, 2) ~= size(el, 2) || size(rdm, 2) ~= size(az, 2)
        error('RDM/RAM-El/RAM-Az의 H 또는 W 크기가 서로 다릅니다.');
    end

    if size(rdm, 4) ~= size(el, 4) || size(rdm, 4) ~= size(az, 4)
        error('RDM/RAM-El/RAM-Az의 frame 수 T가 서로 다릅니다.');
    end

    X_stacked = cat(3, rdm, el, az);  % [H W 3 T]
end

function x = normalizeMinMax(x)
    x = (x - min(x(:))) / (max(x(:)) - min(x(:)) + eps('single'));
end

function data4D = ensure4D(data)
    if ndims(data) == 3
        [h, w, t] = size(data);
        data4D = reshape(data, [h, w, 1, t]);
    elseif ndims(data) == 4
        data4D = data;
    else
        error('지원하지 않는 데이터 차원입니다. 현재 ndims = %d', ndims(data));
    end
end

% =========================================================================
% 6. Validation
% =========================================================================
fprintf('채점을 진행합니다...\n');
YPred = classify(net, XValidation, 'SequencePaddingDirection', 'left');

accuracy = sum(YPred == YValidation) / numel(YValidation);

fprintf('\n======================================\n');
fprintf('🏆 3-Branch CNN-LSTM 검증 정확도: %.2f%%\n', accuracy * 100);
fprintf('======================================\n');

figure('Name', '가위바위보 3-Branch CNN-LSTM 분류 결과');
confusionchart(YValidation, YPred, ...
    'Title', '3-Branch CNN-LSTM: RDM + RAM-El + RAM-Az', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

% =========================================================================
% 7. Model Save
% =========================================================================
saveDir = fullfile(parentDir, "saved_models");

if ~isfolder(saveDir)
    mkdir(saveDir);
end

timestamp = string(datetime("now", "Format", "yyyyMMdd_HHmmss"));
modelSaveName = "soli_3branch_cnn_lstm_" + timestamp + ".mat";
modelSavePath = fullfile(saveDir, modelSaveName);

classNames = categories(YAll);

targetInfo = struct();
targetInfo.parentDir = parentDir;
targetInfo.gestures = gestures;
targetInfo.branches = branches;
targetInfo.trainRatio = trainRatio;
targetInfo.numTotalFiles = numTotalFiles;
targetInfo.numTrain = numTrain;
targetInfo.numValidation = numel(YValidation);
targetInfo.inputSize = inputSize;

save(modelSavePath, ...
    "net", ...
    "classNames", ...
    "accuracy", ...
    "inputSize", ...
    "targetInfo", ...
    "options", ...
    "-v7.3");

fprintf("\n======================================\n");
fprintf("💾 모델 저장 완료\n");
fprintf("%s\n", modelSavePath);
fprintf("======================================\n");