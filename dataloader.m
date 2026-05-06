clear; clc;

% ============================================================
% Settings
% ============================================================
dataDir = "C:/Users/JUN-PC/Downloads/SoliData/dsp";
targetT = 50;      % 모든 sequence 길이를 50 frame으로 맞춤
numChannels = 4;

files = dir(fullfile(dataDir, "**", "*.h5"));

X = {};
Y = [];
gestureIDs = [];
sessionIDs = [];
instanceIDs = [];

for k = 1:numel(files)
    filePath = fullfile(files(k).folder, files(k).name);

    [gestureID, sessionID, instanceID] = parseSoliFilename(files(k).name);

    [seq, label] = loadSoliH5Sequence(filePath, targetT);

    X{end+1,1} = seq;       % 32 x 32 x 4 x targetT
    Y(end+1,1) = label;

    gestureIDs(end+1,1) = gestureID;
    sessionIDs(end+1,1) = sessionID;
    instanceIDs(end+1,1) = instanceID;
end

Y = categorical(Y);

fprintf("Loaded %d instances\n", numel(X));
disp("Example sequence size:");
disp(size(X{1}));
disp("Example label:");
disp(Y(1));