% =========================================================================
% 1. 데이터 경로 및 환경 설정
% =========================================================================
% 최상위 데이터 폴더 경로
baseDir = 'C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset2';

parallel.gpu.enableCUDAForwardCompatibility(true);
% 클래스(제스처) 폴더 리스트
gestures = {'RockSingleBranch', 'PaperSingleBranch', 'ScissorSingleBranch'};

XAll = {};
YAll = {};

fprintf('데이터 탐색 및 로드를 시작합니다...\n');

% =========================================================================
% 2. 폴더별 데이터 로딩 및 라벨링
% =========================================================================
for i = 1:length(gestures)
    currentFolder = gestures{i};
    fullFolderPath = fullfile(baseDir, currentFolder);
    
    % 해당 폴더 내의 모든 .h5 파일 목록 가져오기
    fileList = dir(fullfile(fullFolderPath, '*.h5'));
    
    if isempty(fileList)
        fprintf('경고: [%s] 폴더에 .h5 파일이 없습니다.\n', currentFolder);
        continue;
    end
    
    % 클래스 명 결정 (Rock, Paper, Scissor)
    className = strrep(currentFolder, 'Stacked', '');
    
    for f = 1:length(fileList)
        filePath = fullfile(fileList(f).folder, fileList(f).name);
        
        try
            % [핵심] Stacked 데이터 로드 및 차원 재배열 함수 호출
            X = loadAndPreprocessStackedH5(filePath);
            
            XAll{end+1, 1} = X;
            YAll{end+1, 1} = className;
            
        catch ME
            fprintf('파일 로드 실패 (%s): %s\n', fileList(f).name, ME.message);
        end
    end
    fprintf('[%s] 로드 완료 (파일 수: %d)\n', className, length(fileList));
end

% 라벨을 분류형(Categorical)으로 변환
YAll = categorical(YAll);
numClasses = numel(categories(YAll));
numTotalFiles = length(XAll);

fprintf('\n전체 데이터 로드 성공: %d 샘플 (클래스: %d개)\n', numTotalFiles, numClasses);

% =========================================================================
% 3. 데이터 셔플링 및 Train / Validation 분할 (8:2)
% =========================================================================
rng('default'); % 재현성을 위한 시드 고정
shuffleIdx = randperm(numTotalFiles);
XAll = XAll(shuffleIdx);
YAll = YAll(shuffleIdx);

trainRatio = 0.8;
numTrain = round(numTotalFiles * trainRatio);

XTrain = XAll(1:numTrain);
YTrain = YAll(1:numTrain);
XValidation = XAll(numTrain+1:end);
YValidation = YAll(numTrain+1:end);

% =========================================================================
% 4. 3채널 CNN + LSTM 네트워크 구성
% =========================================================================
% 입력 크기 자동 감지 (75 x 27 x 3)
[h, w, c, ~] = size(XTrain{1});
inputSize = [h, w, c];

layers = [
    sequenceInputLayer(inputSize, 'Name', 'input')
    sequenceFoldingLayer('Name', 'fold')
    
    % 특징 추출 (3채널 정보를 효과적으로 융합)
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    
    sequenceUnfoldingLayer('Name', 'unfold')
    flattenLayer('Name', 'flatten')
    
    % 시계열 패턴 분석
    lstmLayer(128, 'OutputMode', 'last', 'Name', 'lstm')
    
    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'class_output')
];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, 'fold/miniBatchSize', 'unfold/miniBatchSize');

% =========================================================================
% 5. 학습 옵션 및 실행
% =========================================================================
options = trainingOptions('adam', ...
    'MaxEpochs', 20, ...            
    'MiniBatchSize', 16, ...        
    'InitialLearnRate', 0.001, ...
    'SequencePaddingDirection', 'left', ...
    'ValidationData', {XValidation, YValidation}, ...
    'ValidationFrequency', 20, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

disp('🚀 3채널 통합 모델 학습을 시작합니다...');
net = trainNetwork(XTrain, YTrain, lgraph, options);

% =========================================================================
% 6. 성능 평가 및 혼동 행렬 출력
% =========================================================================
YPred = classify(net, XValidation, 'SequencePaddingDirection', 'left');
accuracy = sum(YPred == YValidation) / numel(YValidation);

fprintf('\n======================================\n');
fprintf('🏆 최종 검증 정확도: %.2f%%\n', accuracy * 100);
fprintf('======================================\n');

figure;
confusionchart(YValidation, YPred, 'Title', '가위바위보 3채널 통합 인식 결과');

% =========================================================================
% --- [로컬 함수] Stacked H5 로드 및 정규화 ---
% =========================================================================
function X = loadAndPreprocessStackedH5(filePath)
    % 1. 데이터 읽기 (파이썬 shape [3, 128, 27, 75] -> 매트랩 [75, 27, 128, 3])
    data = single(h5read(filePath, '/tensor_stacked'));
    
    % 2. 차원 순서 변경: [H, W, Time, Channel] -> [H, W, Channel, Time]
    % CNN-LSTM은 매 프레임(Time)마다 [H, W, Channel] 이미지가 들어오는 구조여야 함
    data = permute(data, [1, 2, 4, 3]); % 결과: [75, 27, 3, 128]
    
    % 3. 채널별 개별 정규화 (RDM, RAM_el, RAM_az의 스케일 차이 보정)
    X = zeros(size(data), 'single');
    for ch = 1:3
        currentCh = data(:, :, ch, :);
        dMin = min(currentCh(:));
        dMax = max(currentCh(:));
        if dMax > dMin
            X(:, :, ch, :) = (currentCh - dMin) / (dMax - dMin);
        else
            X(:, :, ch, :) = currentCh;
        end
    end
end