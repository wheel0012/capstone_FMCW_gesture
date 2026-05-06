clear; clc; close all;

% ============================================================
% 설정
% ============================================================
dataDir = "C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset\RockPaperScissor_Dataset";

% 네가 저장한 RPS 모델 파일명에 맞게 수정
modelFile = "rps_cnn_lstm_transfer_gap_net.mat";
% modelFile = "rps_cnn_lstm_transfer_gap_net.mat";

targetT = 75;

channelToShow = 1;   % MATLAB index: ch0이면 1, ch1이면 2, ..., ch11이면 12

% ============================================================
% 모델 로드
% ============================================================
S = load(modelFile);

% 저장 변수명이 rpsNet인지 net인지 자동 처리
if isfield(S, "rpsNet")
    net = S.rpsNet;
elseif isfield(S, "net")
    net = S.net;
else
    error("Model file must contain variable 'rpsNet' or 'net'.");
end

if isfield(S, "classNames")
    classNames = S.classNames;
else
    classNames = categories(net.Layers(end).Classes);
end

% ============================================================
% 사용자 입력
% ============================================================
fprintf("\nAvailable classes:\n");
fprintf("  idle\n");
fprintf("  paper\n");
fprintf("  rock\n");
fprintf("  scissor\n\n");

classInput = input("Class [idle/paper/rock/scissor]: ", "s");
classInput = lower(strtrim(classInput));

switch classInput
    case "idle"
        folderName = "IdleSingleBranch";
        trueLabel = categorical("idle");
    case "paper"
        folderName = "PaperSingleBranch";
        trueLabel = categorical("paper");
    case "rock"
        folderName = "RockSingleBranch";
        trueLabel = categorical("rock");
    case "scissor"
        folderName = "ScissorSingleBranch";
        trueLabel = categorical("scissor");
    otherwise
        error("Invalid class input.");
end

gestureID = input("gesture_XX 값을 입력하세요. 전체 파일 목록을 보려면 -1: ");
secID = input("30sec_X 값을 입력하세요. 전체 파일 목록을 보려면 -1: ");

folderPath = fullfile(dataDir, folderName);

if ~isfolder(folderPath)
    error("Folder not found: %s", folderPath);
end

files = dir(fullfile(folderPath, "*.h5"));

% gesture/sec 조건으로 필터링
matched = [];

for k = 1:numel(files)
    fname = string(files(k).name);

    gestureMatch = regexp(fname, "_gesture_(\d+)_", "tokens");
    secMatch = regexp(fname, "30sec_(\d+)", "tokens");

    if isempty(gestureMatch) || isempty(secMatch)
        continue;
    end

    fileGestureID = str2double(gestureMatch{1}{1});
    fileSecID = str2double(secMatch{1}{1});

    if gestureID ~= -1 && fileGestureID ~= gestureID
        continue;
    end

    if secID ~= -1 && fileSecID ~= secID
        continue;
    end

    matched = [matched; files(k)]; %#ok<AGROW>
end

fprintf("\nFound %d file(s).\n", numel(matched));

for k = 1:numel(matched)
    fprintf("[%d] %s\n", k, matched(k).name);
end

if isempty(matched)
    error("No matching files.");
end

fileIdx = input("\n볼 file index를 입력하세요: ");

if fileIdx < 1 || fileIdx > numel(matched)
    error("Invalid file index.");
end

filePath = fullfile(matched(fileIdx).folder, matched(fileIdx).name);

fprintf("\nSelected file:\n%s\n", filePath);

% ============================================================
% 데이터 로드
% ============================================================
Xseq = loadOneRPSH5(filePath, targetT);
% Xseq shape: 128 x 27 x 12 x T

fprintf("\nLoaded sequence size:\n");
disp(size(Xseq));

% ============================================================
% 예측
% ============================================================
[predLabel, scores] = classify(net, {Xseq});

fprintf("\nTrue label: %s\n", string(trueLabel));
fprintf("Predicted label: %s\n", string(predLabel));

[conf, maxIdx] = max(scores);
fprintf("Confidence: %.2f%%\n", conf * 100);

% ============================================================
% 단일 채널 + probability 시각화
% ============================================================
figure("Name", "RPS CNN-LSTM Demo", "Position", [100 100 1000 450]);

subplot(1,2,1);
hImg = imagesc(Xseq(:,:,channelToShow,1));
axis image;
colorbar;
title(sprintf("RDI Sequence | ch%d", channelToShow - 1));
xlabel("Doppler bin");
ylabel("Range bin");

subplot(1,2,2);
bar(scores);
ylim([0 1]);
grid on;
title("Class probability");
xlabel("Gesture class");
ylabel("Probability");

xticks(1:numel(classNames));
xticklabels(classNames);

sgtitle(sprintf("True=%s | Pred=%s | Confidence=%.2f%%", ...
    string(trueLabel), string(predLabel), conf * 100));

% 단일 채널 animation
T = size(Xseq, 4);

for t = 1:T
    subplot(1,2,1);
    set(hImg, "CData", Xseq(:,:,channelToShow,t));
    title(sprintf("RDI Sequence | ch%d | frame %d/%d", ...
        channelToShow - 1, t, T));
    drawnow;
    pause(0.03);
end

% ============================================================
% 12-channel animation
% ============================================================
figure("Name", "12-channel RPS RDI Demo", "Position", [100 100 1400 750]);

pause(1);

for t = 1:T
    for ch = 1:12
        subplot(3,5,ch);
        imagesc(Xseq(:,:,ch,t));
        axis image;
        colorbar;
        title(sprintf("ch%d | frame %d/%d", ch-1, t, T));
        xlabel("Doppler bin");
        ylabel("Range bin");
    end

    subplot(3,5,[13 14 15]);
    bar(scores);
    ylim([0 1]);
    grid on;
    xticks(1:numel(classNames));
    xticklabels(classNames);
    title(sprintf("True=%s | Pred=%s | Confidence=%.2f%%", ...
        string(trueLabel), string(predLabel), conf * 100));
    xlabel("Gesture class");
    ylabel("Probability");

    drawnow;
    pause(0.03);
end

% ============================================================
% Helper function
% ============================================================

function seq = loadOneRPSH5(h5Path, targetT)
% Input H5:
%   /tensor_rdm : expected logically 12 x 128 x 27 x T
%
% Output:
%   seq : 128 x 27 x 12 x targetT

    if ~isfile(h5Path)
        error("File not found: %s", h5Path);
    end

    info = h5info(h5Path);
    datasetNames = string({info.Datasets.Name});

    if ~any(datasetNames == "tensor_rdm")
        error("Dataset '/tensor_rdm' not found.");
    end

    tensor = h5read(h5Path, "/tensor_rdm");
    tensor = single(tensor);

    sz = size(tensor);

    if numel(sz) ~= 4
        error("Expected tensor_rdm to be 4D, got size: %s", mat2str(sz));
    end

    % ------------------------------------------------------------
    % Convert to canonical MATLAB training format:
    %   128 x 27 x 12 x T
    % ------------------------------------------------------------
    if sz(1) == 12 && sz(2) == 128 && sz(3) == 27
        % 12 x 128 x 27 x T
        seq = permute(tensor, [2 3 1 4]);

    elseif sz(1) == 12 && sz(2) == 27 && sz(3) == 128
        % 12 x 27 x 128 x T
        seq = permute(tensor, [3 2 1 4]);

    elseif sz(4) == 12 && sz(3) == 128 && sz(2) == 27
        % T x 27 x 128 x 12
        seq = permute(tensor, [3 2 4 1]);

    elseif sz(4) == 12 && sz(2) == 128 && sz(3) == 27
        % T x 128 x 27 x 12
        seq = permute(tensor, [2 3 4 1]);

    else
        error("Unsupported tensor_rdm size: %s", mat2str(sz));
    end

    if size(seq,1) ~= 128 || size(seq,2) ~= 27 || size(seq,3) ~= 12
        error("After permute, expected 128 x 27 x 12 x T, got %s", mat2str(size(seq)));
    end

    % Normalize per instance
    seq = normalizeTo01(seq);

    % Fix sequence length
    seq = fixSequenceLength4D(seq, targetT);
end

function out = normalizeTo01(x)
    x = single(x);
    xmin = min(x(:));
    xmax = max(x(:));

    if xmax > xmin
        out = (x - xmin) ./ (xmax - xmin);
    else
        out = zeros(size(x), "single");
    end
end

function seqFixed = fixSequenceLength4D(seq, targetT)
% seq: H x W x C x T

    T = size(seq, 4);

    if T == targetT
        seqFixed = seq;
        return;
    end

    if T > targetT
        startIdx = floor((T - targetT) / 2) + 1;
        endIdx = startIdx + targetT - 1;
        seqFixed = seq(:,:,:,startIdx:endIdx);
    else
        [H, W, C, ~] = size(seq);
        seqFixed = zeros(H, W, C, targetT, "single");
        seqFixed(:,:,:,1:T) = seq;

        for t = T+1:targetT
            seqFixed(:,:,:,t) = seq(:,:,:,T);
        end
    end
end