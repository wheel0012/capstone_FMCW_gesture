% ============================================================
% 설정
% ============================================================
dataDir = "C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset3\PaperSingleBranch";
modelFile = "C:\Users\JUN-PC\Documents\MATLAB\rps_cnn_lstm_transfer_gap_net._80p.mat";

targetT = 50;
channelToShow = 1;   % MATLAB index: ch0이면 1, ch1이면 2

load(modelFile, "net", "classNames");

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
[Xseq, trueLabel] = loadSoliH5Sequence(filePath, targetT);
% Xseq shape: 32 x 32 x 4 x T

% ============================================================
% 예측
% ============================================================
[predLabel, scores] = classify(net, {Xseq});

fprintf("\nTrue label: %s\n", string(trueLabel));
fprintf("Predicted label: %s\n", string(predLabel));

[conf, maxIdx] = max(scores);
fprintf("Confidence: %.2f%%\n", conf * 100);

% ============================================================
% 시각화
% ============================================================
figure("Name", "Soli CNN-LSTM Demo", "Position", [100 100 1000 450]);

subplot(1,2,1);
hImg = imagesc(Xseq(:,:,channelToShow,1));
axis image;
colorbar;
title(sprintf("RDI Sequence | %s", h5Files(fileIdx).name), "Interpreter", "none");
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

figure("Name", "4-channel RDI Demo", "Position", [100 100 1200 600]);

T = size(Xseq, 4);
pause(3);

for t = 1:T
    for ch = 1:4
        subplot(2,3,ch);
        imagesc(Xseq(:,:,ch,t));
        axis image;
        colorbar;
        title(sprintf("ch%d | frame %d/%d", ch-1, t, T));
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

    title(sprintf("True=%s | Pred=%s", string(trueLabel), string(predLabel)));
    xlabel("Gesture class");
    ylabel("Probability");

    drawnow;
    pause(0.003);
end