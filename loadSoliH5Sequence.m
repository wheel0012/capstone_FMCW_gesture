function [seq, label] = loadSoliH5Sequence(filePath, targetT)
    % Output:
    % seq: 32 x 32 x 4 x targetT
    % label: scalar class label

    H = 32;
    W = 32;
    C = 4;

    % ch0로 frame 수 확인
    ch0 = h5read(filePath, "/ch0");

    % MATLAB h5read는 Python에서 [T,1024]로 저장한 배열을
    % [1024,T]처럼 읽을 수 있음.
    if size(ch0,1) == 1024
        T = size(ch0,2);
    elseif size(ch0,2) == 1024
        T = size(ch0,1);
    else
        error("Unexpected ch0 shape in %s", filePath);
    end

    seq = zeros(H, W, C, T, "single");

    for ch = 0:3
        key = "/ch" + string(ch);
        data = h5read(filePath, key);

        % data를 [T,1024]로 정리
        if size(data,1) == 1024
            data = data';
        elseif size(data,2) == 1024
            % already [T,1024]
        else
            error("Unexpected shape in %s of file %s", key, filePath);
        end

        data = single(data);

        for t = 1:T
            frameVec = data(t, :);

            % 1024 -> 32 x 32
            frameImg = reshape(frameVec, [H W]);

            % 그림 방향이 논문과 다르면 아래 중 하나를 테스트
            % frameImg = frameImg';
            % frameImg = flipud(frameImg);
            % frameImg = fliplr(frameImg);

            seq(:,:,ch+1,t) = frameImg;
        end
    end

    % label 읽기
    if hasH5Dataset(filePath, "/label")
        labels = h5read(filePath, "/label");
        labels = labels(:);
        label = labels(1);
    else
        [~, fileName, ext] = fileparts(filePath);
        [gestureID, ~, ~] = parseSoliFilename(fileName + ext);
        label = gestureID;
    end

    % sequence length 고정
    seq = fixSequenceLength(seq, targetT);
end