function seqFixed = fixSequenceLength(seq, targetT)
    % seq: 32 x 32 x 4 x T

    T = size(seq, 4);

    if T == targetT
        seqFixed = seq;
        return;
    end

    if T > targetT
        % 가운데 targetT frame만 사용
        startIdx = floor((T - targetT) / 2) + 1;
        endIdx = startIdx + targetT - 1;
        seqFixed = seq(:,:,:,startIdx:endIdx);
    else
        % 부족하면 zero-padding
        [H, W, C, ~] = size(seq);
        seqFixed = zeros(H, W, C, targetT, "single");
        seqFixed(:,:,:,1:T) = seq;
    end
end