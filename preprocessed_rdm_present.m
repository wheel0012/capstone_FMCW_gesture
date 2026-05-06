% ============================================================
% 설정
% ============================================================
dataDir = "C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset3\PaperSingleBranch";
modelFile = "C:\Users\JUN-PC\Documents\MATLAB\rps_cnn_lstm_transfer_net.mat";

targetT = 75;
channelToShow = 1;

load(modelFile, "rpsNet", "classNames");

% ============================================================
% h5 파일 목록 불러오기
% ============================================================
h5Files = dir(fullfile(dataDir, "*.h5"));

if isempty(h5Files)
    error("No .h5 files found in: %s", dataDir);
end

fprintf("\nAvailable H5 files:\n");
fprintf("--------------------------------------------------\n");

for i = 1:numel(h5Files)
    fprintf("[%3d] %s\n", i, h5Files(i).name);
end

fprintf("--------------------------------------------------\n");

% ============================================================
% 사용자 입력: 파일 index 선택
% ============================================================
fileIdx = input("Select file index: ");

if fileIdx < 1 || fileIdx > numel(h5Files) || fileIdx ~= floor(fileIdx)
    error("Invalid file index. Please choose between 1 and %d.", numel(h5Files));
end

filePath = fullfile(h5Files(fileIdx).folder, h5Files(fileIdx).name);

fprintf("\nSelected file: %s\n", h5Files(fileIdx).name);

% ============================================================
% 데이터 로드
% ============================================================
[Xseq, trueLabel] = loadTensorRDMSequence(filePath, targetT);

% Xseq shape: 32 x 32 x 4 x T
fprintf("\nLoaded Xseq size: %s\n", mat2str(size(Xseq)));

% ============================================================
% 예측
% ============================================================
[predLabel, scores] = classify(rpsNet, {Xseq});

fprintf("\nTrue label: %s\n", string(trueLabel));
fprintf("Predicted label: %s\n", string(predLabel));

[conf, maxIdx] = max(scores);
fprintf("Confidence: %.2f%%\n", conf * 100);

% ============================================================
% color scale 고정
% ============================================================
climCh = cell(1,4);

for ch = 1:4
    c = [min(Xseq(:,:,ch,:), [], "all"), max(Xseq(:,:,ch,:), [], "all")];
    climCh{ch} = fixClim(c);
end

% ============================================================
% 첫 프레임 시각화
% ============================================================
figure("Name", "Tensor RDM CNN-LSTM Demo", "Position", [100 100 1000 450]);

subplot(1,2,1);
imagesc(Xseq(:,:,channelToShow,1));
axis image;
colorbar;
clim(climCh{channelToShow});
title(sprintf("Tensor RDM | ch%d | %s", channelToShow-1, h5Files(fileIdx).name), ...
    "Interpreter", "none");
xlabel("Doppler / velocity bin");
ylabel("Range bin");

subplot(1,2,2);
bar(scores);
ylim([0 1]);
grid on;
title("Class probability");
xlabel("Gesture class");
ylabel("Probability");

if exist("classNames", "var")
    xticks(1:numel(classNames));
    xticklabels(classNames);
else
    xticks(1:numel(scores));
end

sgtitle(sprintf("File=%s | True=%s | Pred=%s | Confidence=%.2f%%", ...
    h5Files(fileIdx).name, string(trueLabel), string(predLabel), conf * 100), ...
    "Interpreter", "none");

% ============================================================
% frame animation
% ============================================================
figure("Name", "4-channel Tensor RDM Demo", "Position", [100 100 1200 600]);

T = size(Xseq, 4);
pause(1);

for t = 1:T
    for ch = 1:4
        subplot(2,3,ch);
        imagesc(Xseq(:,:,ch,t));
        axis image;
        colorbar;
        clim(climCh{ch});
        title(sprintf("virtual ch%d | frame %d/%d", ch-1, t, T));
        xlabel("Doppler bin");
        ylabel("Range bin");
    end

    subplot(2,3,[5 6]);
    bar(scores);
    ylim([0 1]);
    grid on;

    if exist("classNames", "var")
        xticks(1:numel(classNames));
        xticklabels(classNames);
    else
        xticks(1:numel(scores));
    end

    title(sprintf("True=%s | Pred=%s | Confidence=%.2f%%", ...
        string(trueLabel), string(predLabel), conf * 100));
    xlabel("Gesture class");
    ylabel("Probability");

    drawnow;
    pause(0.03);
end

% ============================================================
% local functions
% ============================================================
function [Xseq, label] = loadTensorRDMSequence(filePath, targetT)
    datasetName = "/tensor_rdm";

    info = h5info(filePath);
    datasetNames = string({info.Datasets.Name});

    if ~ismember("tensor_rdm", datasetNames)
        fprintf("\nAvailable datasets in %s:\n", filePath);
        disp(datasetNames);
        error("Dataset '/tensor_rdm' not found.");
    end

    X = h5read(filePath, datasetName);
    X = single(X);

    fprintf("Raw tensor_rdm size from MATLAB h5read: %s\n", mat2str(size(X)));

    if ndims(X) ~= 4
        error("Expected 4-D tensor, but got: %s", mat2str(size(X)));
    end

    sz = size(X);

    % ========================================================
    % 목표 shape:
    %   128 x 27 x 12 x T
    %
    % 가능한 h5read 결과:
    %   Case A: 12 x 128 x 27 x T
    %   Case B: T x 27 x 128 x 12
    %   Case C: 128 x 27 x 12 x T
    % ========================================================

    if sz(1) == 12 && sz(2) == 128 && sz(3) == 27
        % 12 x 128 x 27 x T
        % -> 128 x 27 x 12 x T
        fprintf("Detected layout: 12 x 128 x 27 x T\n");
        X = permute(X, [2 3 1 4]);

    elseif sz(1) == targetT && sz(2) == 27 && sz(3) == 128 && sz(4) == 12
        % T x 27 x 128 x 12
        % -> 128 x 27 x 12 x T
        fprintf("Detected layout: T x 27 x 128 x 12\n");
        X = permute(X, [3 2 4 1]);

    elseif sz(1) == 128 && sz(2) == 27 && sz(3) == 12
        % 이미 128 x 27 x 12 x T
        fprintf("Detected layout: 128 x 27 x 12 x T\n");
        % 그대로 사용

    elseif sz(1) == 75 && sz(2) == 27 && sz(3) == 128 && sz(4) == 12
        % targetT가 75가 아니어도 raw가 75 frame인 경우
        % -> 128 x 27 x 12 x 75
        fprintf("Detected layout: 75 x 27 x 128 x 12\n");
        X = permute(X, [3 2 4 1]);

    else
        error("Unknown tensor layout: %s. Need to map it to 128 x 27 x 12 x T.", mat2str(sz));
    end

    fprintf("After layout conversion: %s\n", mat2str(size(X)));

    % ========================================================
    % 변환 후 shape 확인
    % ========================================================
    if size(X,1) ~= 128 || size(X,2) ~= 27 || size(X,3) ~= 12
        error("Converted X must be 128 x 27 x 12 x T, but got: %s", mat2str(size(X)));
    end

    % ========================================================
    % targetT 맞추기
    % ========================================================
    T = size(X, 4);

    if T >= targetT
        X = X(:,:,:,1:targetT);
    else
        pad = zeros(size(X,1), size(X,2), size(X,3), targetT - T, "single");
        X = cat(4, X, pad);
    end

    % ========================================================
    % normalization
    % ========================================================
    xmin = min(X(:));
    xmax = max(X(:));

    if xmax > xmin
        X = (X - xmin) ./ (xmax - xmin);
    else
        X = zeros(size(X), "single");
    end

    Xseq = X;

    fprintf("Final model input Xseq size: %s\n", mat2str(size(Xseq)));

    label = getLabelFromFileNameOrFolder(filePath);
end

function label = getLabelFromFileNameOrFolder(filePath)
    [folderPath, fileName, ~] = fileparts(filePath);
    [~, folderName] = fileparts(folderPath);

    s = lower(string(fileName) + "_" + string(folderName));

    if contains(s, "rock")
        label = categorical("Rock");
    elseif contains(s, "paper")
        label = categorical("Paper");
    elseif contains(s, "scissor")
        label = categorical("Scissor");
    elseif contains(s, "idle")
        label = categorical("Idle");
    else
        label = categorical("Unknown");
    end
end

function c = fixClim(c)
    if c(1) == c(2)
        epsVal = max(abs(c(1)) * 1e-3, 1e-6);
        c = [c(1) - epsVal, c(2) + epsVal];
    end
end