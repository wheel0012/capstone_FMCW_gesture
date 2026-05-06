rng(0);

N = numel(X);
idx = randperm(N);

numTrain = floor(0.8 * N);
trainIdx = idx(1:numTrain);
valIdx = idx(numTrain+1:end);

XTrain = X(trainIdx);
YTrain = Y(trainIdx);

XVal = X(valIdx);
YVal = Y(valIdx);