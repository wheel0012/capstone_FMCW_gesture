numClasses = numel(categories(Y));
parallel.gpu.enableCUDAForwardCompatibility(true)
layers = [
    sequenceInputLayer([32 32 4], "Name", "input")%, "Normalization", "none")

    sequenceFoldingLayer("Name", "fold")

    convolution2dLayer(3, 16, "Padding", "same", "Name", "conv1")
    batchNormalizationLayer("Name", "bn1")
    reluLayer("Name", "relu1")
    % maxPooling2dLayer(2, "Stride", 2, "Name", "pool1")  % 제거

    convolution2dLayer(3, 32, "Padding", "same", "Name", "conv2")
    batchNormalizationLayer("Name", "bn2")
    reluLayer("Name", "relu2")
    maxPooling2dLayer(2, "Stride", 2, "Name", "pool2")

    convolution2dLayer(3, 64, "Padding", "same", "Name", "conv3")
    batchNormalizationLayer("Name", "bn3")
    reluLayer("Name", "relu3")
    maxPooling2dLayer(2, "Stride", 2, "Name", "pool3")

    flattenLayer("Name", "flatten")

    sequenceUnfoldingLayer("Name", "unfold")

    lstmLayer(256, "OutputMode", "last", "Name", "lstm")

    dropoutLayer(0.3, "Name", "dropout")

    fullyConnectedLayer(64, "Name", "fc1")
    reluLayer("Name", "relu_fc")

    fullyConnectedLayer(numClasses, "Name", "fc_out")
    softmaxLayer("Name", "softmax")
    classificationLayer("Name", "classification")
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "fold/miniBatchSize", "unfold/miniBatchSize");

analyzeNetwork(lgraph);

options = trainingOptions("adam", ...
    "MaxEpochs", 20, ...
    "MiniBatchSize", 128, ...
    "InitialLearnRate", 1e-3, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XVal, YVal}, ...
    "ValidationFrequency", 20, ...
    "Plots", "training-progress", ...
    "Verbose", true);

net = trainNetwork(XTrain, YTrain, lgraph, options);

YPred = classify(net, XVal);

acc = mean(YPred == YVal);
fprintf("Validation accuracy: %.2f%%\n", acc * 100);

figure;
confusionchart(YVal, YPred);
title("CNN-LSTM Validation Confusion Matrix");
classNames = categories(Y);
save("soli_cnn_lstm_net.mat", "net");