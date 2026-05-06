rng(0);

classes = categories(Y);
trainIdx = false(numel(Y),1);
valIdx = false(numel(Y),1);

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

disp("Train distribution");
tabulate(YTrain)

disp("Validation distribution");
tabulate(YVal)