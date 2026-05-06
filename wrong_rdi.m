wrongIdx = find(YPred ~= YVal);

for n = 1:min(10, numel(wrongIdx))
    i = wrongIdx(n);
    fprintf("idx=%d, true=%s, pred=%s\n", ...
        i, string(YVal(i)), string(YPred(i)));
end