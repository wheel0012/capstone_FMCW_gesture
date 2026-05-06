% ============================================================
% 설정
% ============================================================
baseDir = "C:\Users\JUN-PC\Downloads\ScissorMultiBranch_0506\ScissorMultiBranch";

rdmDir   = fullfile(baseDir, "ScissorRDM");
rameDir  = fullfile(baseDir, "ScissorRAM-El");   % 폴더명에 맞게 수정
ramaDir  = fullfile(baseDir, "ScissorRAM-Az");   % 폴더명에 맞게 수정

modelFile = "C:\Users\JUN-PC\Downloads\ScissorMultiBranch_0506\saved_models\soli_3branch_cnn_lstm_20260507_002404.mat";

targetT = 75;

load(modelFile, "net", "classNames");

% ============================================================
% RDM 기준 h5 파일 목록 불러오기
% ============================================================
h5Files = dir(fullfile(rdmDir, "*.h5"));

if isempty(h5Files)
    error("No .h5 files found in: %s", rdmDir);
end

fprintf("\nAvailable H5 files based on RDM folder:\n");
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

fileName = string(h5Files(fileIdx).name);

% --------------------------------------------------
% 파일명 끝의 _RDM / _RAM_El / _RAM_Az 제거해서 공통 prefix 추출
% 예:
%   gesture_09_RDM.h5      -> gesture_09
%   gesture_09_RAM_El.h5   -> gesture_09
%   gesture_09_RAM_Az.h5   -> gesture_09
% --------------------------------------------------
baseName = regexprep(fileName, '_(RDM|RAM_El|RAM_Az)\.h5$', '');

if strcmp(baseName, fileName)
    error("Filename format not recognized: %s", fileName);
end

rdmFileName  = baseName + "_RDM.h5";
rameFileName = baseName + "_RAM_El.h5";
ramaFileName = baseName + "_RAM_Az.h5";

rdmPath  = fullfile(rdmDir,  rdmFileName);
ramePath = fullfile(rameDir, rameFileName);
ramaPath = fullfile(ramaDir, ramaFileName);

if ~isfile(rdmPath)
    error("RDM file not found: %s", rdmPath);
end

if ~isfile(ramePath)
    error("RAM-E file not found: %s", ramePath);
end

if ~isfile(ramaPath)
    error("RAM-A file not found: %s", ramaPath);
end
fprintf("\nSelected sample base name: %s\n", baseName);
fprintf("RDM    file: %s\n", rdmFileName);
fprintf("RAM-E  file: %s\n", rameFileName);
fprintf("RAM-Az file: %s\n", ramaFileName);

% ============================================================
% 데이터 로드
% ============================================================
Xrdm  = loadRadarTensorSequence(rdmPath,  "tensor_rdm",    targetT);
Xrame = loadRadarTensorSequence(ramePath, "tensor_ram_el", targetT);
Xrama = loadRadarTensorSequence(ramaPath, "tensor_ram_az", targetT);

% shape:
% Xrdm  : H x W x 1 x T
% Xrame : H x W x 1 x T
% Xrama : H x W x 1 x T

trueLabel = getLabelFromPath(rdmPath);

% ============================================================
% 예측
% ============================================================
Xseq = cat(3, Xrdm, Xrame, Xrama);   % 75 x 27 x 3 x T

[predLabel, scores] = classify(net, {Xseq});

[conf, maxIdx] = max(scores);
fprintf("\nTrue label: %s\n", string(trueLabel));
fprintf("Predicted label: %s\n", string(predLabel));
fprintf("Confidence: %.2f%%\n", conf * 100);
 
% ============================================================
% modality별 temporal 변화량 확인
% ============================================================
dRDM  = squeeze(mean(abs(diff(Xseq(:,:,1,:), 1, 4)), [1 2]));
dRAME = squeeze(mean(abs(diff(Xseq(:,:,2,:), 1, 4)), [1 2]));
dRAMA = squeeze(mean(abs(diff(Xseq(:,:,3,:), 1, 4)), [1 2]));

fprintf("\nMean frame-to-frame change:\n");
fprintf("RDM   : %.6f\n", mean(dRDM));
fprintf("RAM-E : %.6f\n", mean(dRAME));
fprintf("RAM-Az: %.6f\n", mean(dRAMA));

fprintf("\nTemporal std:\n");
fprintf("RDM   : %.6f\n", mean(std(Xseq(:,:,1,:), 0, 4), "all"));
fprintf("RAM-E : %.6f\n", mean(std(Xseq(:,:,2,:), 0, 4), "all"));
fprintf("RAM-Az: %.6f\n", mean(std(Xseq(:,:,3,:), 0, 4), "all"));

figure("Name", "Temporal Change per Modality", ...
       "Position", [100 100 900 400]);

plot(dRDM, "-o"); hold on;
plot(dRAME, "-o");
plot(dRAMA, "-o");
grid on;
legend("RDM", "RAM-E", "RAM-Az", "Location", "best");
xlabel("Frame index");
ylabel("Mean absolute frame difference");
title("Frame-to-frame temporal change");

% ============================================================
% color scale 고정값 계산
% ============================================================
climRDM  = [min(Xseq(:,:,1,:), [], "all"), max(Xseq(:,:,1,:), [], "all")];
climRAME = [min(Xseq(:,:,2,:), [], "all"), max(Xseq(:,:,2,:), [], "all")];
climRAMA = [min(Xseq(:,:,3,:), [], "all"), max(Xseq(:,:,3,:), [], "all")];

% 만약 min=max이면 clim 오류가 나므로 방어
climRDM  = fixClim(climRDM);
climRAME = fixClim(climRAME);
climRAMA = fixClim(climRAMA);

% frame difference용 color scale
diffRDM  = abs(diff(Xseq(:,:,1,:), 1, 4));
diffRAME = abs(diff(Xseq(:,:,2,:), 1, 4));
diffRAMA = abs(diff(Xseq(:,:,3,:), 1, 4));

climDiffRDM  = [0, max(diffRDM,  [], "all")];
climDiffRAME = [0, max(diffRAME, [], "all")];
climDiffRAMA = [0, max(diffRAMA, [], "all")];

climDiffRDM  = fixClim(climDiffRDM);
climDiffRAME = fixClim(climDiffRAME);
climDiffRAMA = fixClim(climDiffRAMA);

% ============================================================
% 첫 프레임 시각화: raw map + class probability
% ============================================================
figure("Name", "RDM / RAM-E / RAM-A CNN-LSTM Demo", ...
       "Position", [100 100 1400 500]);

subplot(1,4,1);
imagesc(Xseq(:,:,1,1));
axis image;
colorbar;
clim(climRDM);
title("RDM | frame 1");
xlabel("Doppler / angle bin");
ylabel("Range bin");

subplot(1,4,2);
imagesc(Xseq(:,:,2,1));
axis image;
colorbar;
clim(climRAME);
title("RAM-E | frame 1");
xlabel("Elevation / Doppler bin");
ylabel("Range bin");

subplot(1,4,3);
imagesc(Xseq(:,:,3,1));
axis image;
colorbar;
clim(climRAMA);
title("RAM-Az | frame 1");
xlabel("Azimuth / Doppler bin");
ylabel("Range bin");

subplot(1,4,4);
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
    fileName, string(trueLabel), string(predLabel), conf * 100), ...
    "Interpreter", "none");

% ============================================================
% frame animation: raw map + frame difference 동시 시각화
% ============================================================
figure("Name", "3-Channel Radar Sequence + Frame Difference Demo", ...
       "Position", [100 100 1500 850]);

T = size(Xseq, 4);

for t = 1:T
    % --------------------------------------------------------
    % raw maps
    % --------------------------------------------------------
    subplot(3,4,1);
    imagesc(Xseq(:,:,1,t));
    axis image;
    colorbar;
    clim(climRDM);
    title(sprintf("RDM | frame %d/%d", t, T));
    xlabel("Doppler / angle bin");
    ylabel("Range bin");

    subplot(3,4,2);
    imagesc(Xseq(:,:,2,t));
    axis image;
    colorbar;
    clim(climRAME);
    title(sprintf("RAM-E | frame %d/%d", t, T));
    xlabel("Elevation / Doppler bin");
    ylabel("Range bin");

    subplot(3,4,3);
    imagesc(Xseq(:,:,3,t));
    axis image;
    colorbar;
    clim(climRAMA);
    title(sprintf("RAM-Az | frame %d/%d", t, T));
    xlabel("Azimuth / Doppler bin");
    ylabel("Range bin");

    % --------------------------------------------------------
    % class probability
    % --------------------------------------------------------
    subplot(3,4,4);
    bar(scores);
    ylim([0 1]);
    grid on;

    if exist("classNames", "var")
        xticks(1:numel(classNames));
        xticklabels(classNames);
    else
        xticks(1:numel(scores));
    end

    title(sprintf("True=%s | Pred=%s", ...
        string(trueLabel), string(predLabel)));
    xlabel("Gesture class");
    ylabel("Probability");

    % --------------------------------------------------------
    % frame difference maps
    % --------------------------------------------------------
    if t == 1
        dImgRDM  = zeros(size(Xseq(:,:,1,t)), "like", Xseq);
        dImgRAME = zeros(size(Xseq(:,:,2,t)), "like", Xseq);
        dImgRAMA = zeros(size(Xseq(:,:,3,t)), "like", Xseq);
    else
        dImgRDM  = abs(Xseq(:,:,1,t) - Xseq(:,:,1,t-1));
        dImgRAME = abs(Xseq(:,:,2,t) - Xseq(:,:,2,t-1));
        dImgRAMA = abs(Xseq(:,:,3,t) - Xseq(:,:,3,t-1));
    end

    subplot(3,4,5);
    imagesc(dImgRDM);
    axis image;
    colorbar;
    clim(climDiffRDM);
    title(sprintf("|RDM(t)-RDM(t-1)|"));
    xlabel("Doppler / angle bin");
    ylabel("Range bin");

    subplot(3,4,6);
    imagesc(dImgRAME);
    axis image;
    colorbar;
    clim(climDiffRAME);
    title(sprintf("|RAM-E(t)-RAM-E(t-1)|"));
    xlabel("Elevation / Doppler bin");
    ylabel("Range bin");

    subplot(3,4,7);
    imagesc(dImgRAMA);
    axis image;
    colorbar;
    clim(climDiffRAMA);
    title(sprintf("|RAM-Az(t)-RAM-Az(t-1)|"));
    xlabel("Azimuth / Doppler bin");
    ylabel("Range bin");

    % --------------------------------------------------------
    % temporal change curve
    % --------------------------------------------------------
    % --------------------------------------------------------
% temporal change curves: modality별 개별 y-scale
% --------------------------------------------------------

    subplot(3,4,9);
    plot(dRDM, "-o");
    hold on;
    if t > 1
        xline(t-1, "--");
    end
    hold off;
    grid on;
    xlabel("Frame transition index");
    ylabel("Mean abs diff");
    title("RDM temporal change");
    
    subplot(3,4,10);
    plot(dRAME, "-o");
    hold on;
    if t > 1
        xline(t-1, "--");
    end
    hold off;
    grid on;
    xlabel("Frame transition index");
    ylabel("Mean abs diff");
    title("RAM-E temporal change");
    
    subplot(3,4,11);
    plot(dRAMA, "-o");
    hold on;
    if t > 1
        xline(t-1, "--");
    end
    hold off;
    grid on;
    xlabel("Frame transition index");
    ylabel("Mean abs diff");
    title("RAM-Az temporal change");
    
    subplot(3,4,12);
    axis off;
    text(0, 0.8, sprintf("Mean frame diff"), "FontWeight", "bold");
    text(0, 0.6, sprintf("RDM    : %.6g", mean(dRDM)));
    text(0, 0.45, sprintf("RAM-E  : %.6g", mean(dRAME)));
    text(0, 0.30, sprintf("RAM-Az : %.6g", mean(dRAMA)));

    sgtitle(sprintf("File=%s | True=%s | Pred=%s | Confidence=%.2f%%", ...
        fileName, string(trueLabel), string(predLabel), conf * 100), ...
        "Interpreter", "none");

    drawnow;
    pause(0.03);
end

function c = fixClim(c)
    if c(1) == c(2)
        epsVal = max(abs(c(1)) * 1e-3, 1e-6);
        c = [c(1) - epsVal, c(2) + epsVal];
    end
end

% ============================================================
% local functions
% ============================================================

function Xseq = loadRadarTensorSequence(filePath, datasetName, targetT)
    info = h5info(filePath);

    datasetNames = string({info.Datasets.Name});

    if ~ismember(datasetName, datasetNames)
        fprintf("\nAvailable datasets in %s:\n", filePath);
        disp(datasetNames);
        error("Dataset '%s' not found in file: %s", datasetName, filePath);
    end

    X = h5read(filePath, "/" + datasetName);

    % 예상 raw shape: 128 x 27 x T
    % MATLAB h5read 결과가 이미 H x W x T 형태라고 가정
    X = single(X);

    if ndims(X) ~= 3
        error("Expected 3-D tensor H x W x T, but got size: %s", mat2str(size(X)));
    end

    H = size(X, 1);
    W = size(X, 2);
    T = size(X, 3);

    % T 길이 맞추기
    if T >= targetT
        X = X(:,:,1:targetT);
    else
        pad = zeros(H, W, targetT - T, "single");
        X = cat(3, X, pad);
    end

    % 정규화: file 단위 min-max
    xmin = min(X(:));
    xmax = max(X(:));

    if xmax > xmin
        X = (X - xmin) ./ (xmax - xmin);
    else
        X = zeros(size(X), "single");
    end

    % sequence input용 shape: H x W x C x T
    Xseq = reshape(X, H, W, 1, targetT);
end

function label = getLabelFromPath(filePath)
    [folderPath, ~, ~] = fileparts(filePath);
    [~, folderName] = fileparts(folderPath);

    folderName = string(folderName);

    if contains(lower(folderName), "rock")
        label = categorical("Rock");
    elseif contains(lower(folderName), "paper")
        label = categorical("Paper");
    elseif contains(lower(folderName), "scissor")
        label = categorical("Scissor");
    elseif contains(lower(folderName), "idle")
        label = categorical("Idle");
    else
        label = categorical("Unknown");
    end
end