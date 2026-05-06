function [seqFeatures, label] = extractSoliAlexNetFeatureSequence( ...
    h5Path, useChannel, net, featureLayer, inputSize, maxSeqLength)

% ============================================================
% Read label
% ============================================================
try
    labelData = h5read(h5Path, "/label");
    label = double(labelData(1));
catch
    % Fallback: use first number in file name as label
    [~, name, ~] = fileparts(h5Path);
    tokens = split(name, "_");
    label = str2double(tokens{1});
end

% ============================================================
% Read Range-Doppler sequence
% ============================================================
datasetName = "/ch" + string(useChannel);
data = h5read(h5Path, datasetName);
data = squeeze(data);

% Expected shape:
% Python/HDF5 original may be [numFrames, 1024]
% MATLAB may read it as [1024, numFrames]
if size(data, 2) == 1024
    frames = data;       % [T, 1024]
elseif size(data, 1) == 1024
    frames = data.';     % [1024, T] -> [T, 1024]
else
    error("Unexpected data size in %s. Expected one dimension to be 1024.", h5Path);
end

frames = single(frames);
numFrames = size(frames, 1);

% ============================================================
% Fix sequence length
% ============================================================
if numFrames >= maxSeqLength
    % 앞에서부터 자름. 필요하면 center crop으로 바꿔도 됨.
    frames = frames(1:maxSeqLength, :);
else
    % 마지막 frame 반복 padding
    pad = repmat(frames(end, :), maxSeqLength - numFrames, 1);
    frames = [frames; pad];
end

% ============================================================
% Determine AlexNet feature dimension dynamically
% ============================================================
testImg = reshape(frames(1, :), [32, 32]);
testImg = mat2gray(double(testImg));
testImg = imresize(testImg, inputSize(1:2));
testImgRGB = single(cat(3, testImg, testImg, testImg));

testFeat = activations(net, testImgRGB, featureLayer, "OutputAs", "columns");
featureDim = size(testFeat, 1);

seqFeatures = zeros(featureDim, maxSeqLength, "single");
seqFeatures(:, 1) = single(testFeat);

% ============================================================
% Extract AlexNet features frame by frame
% ============================================================
for t = 2:maxSeqLength
    img = reshape(frames(t, :), [32, 32]);

    % Normalize image
    img = mat2gray(double(img));

    % Resize to AlexNet input size
    img = imresize(img, inputSize(1:2));

    % Convert grayscale radar map to pseudo-RGB
    imgRGB = single(cat(3, img, img, img));

    % Extract feature
    feat = activations(net, imgRGB, featureLayer, "OutputAs", "columns");

    seqFeatures(:, t) = single(feat);
end

end