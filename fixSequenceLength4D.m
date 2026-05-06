function seqFixed = fixSequenceLength4D(seq, targetT)
% seq: H x W x C x T

    T = size(seq, 4);

    if T == targetT
        seqFixed = seq;
        return;
    end

    if T > targetT
        % center crop
        startIdx = floor((T - targetT) / 2) + 1;
        endIdx = startIdx + targetT - 1;
        seqFixed = seq(:,:,:,startIdx:endIdx);
    else
        % last-frame padding
        [H, W, C, ~] = size(seq);
        seqFixed = zeros(H, W, C, targetT, "single");
        seqFixed(:,:,:,1:T) = seq;

        for t = T+1:targetT
            seqFixed(:,:,:,t) = seq(:,:,:,T);
        end
    end
end