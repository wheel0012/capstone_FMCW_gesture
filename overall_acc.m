YPred = classify(net, XVal);

classes = categories(YVal);

for i = 1:numel(classes)
    cls = classes{i};
    idx = YVal == cls;
    accCls = mean(YPred(idx) == YVal(idx));
    fprintf("class %s accuracy: %.2f%% (%d samples)\n", ...
        cls, accCls * 100, sum(idx));
end

overallAcc = mean(YPred == YVal);
fprintf("Overall validation accuracy: %.2f%%\n", overallAcc * 100);