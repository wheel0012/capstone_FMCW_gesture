clear; clc;

dataDir = "C:\Users\JUN-PC\Downloads\RockPaperScissor_Dataset\RockPaperScissor_Dataset";
targetT = 75;

classFolders = [
    "IdleSingleBranch"
    "PaperSingleBranch"
    "RockSingleBranch"
    "ScissorSingleBranch"
];

classLabels = [
    "idle"
    "paper"
    "rock"
    "scissor"
];

X = {};
Y = [];

for c = 1:numel(classFolders)
    folderPath = fullfile(dataDir, classFolders(c));
    files = dir(fullfile(folderPath, "*.h5"));

    for k = 1:numel(files)
        filePath = fullfile(files(k).folder, files(k).name);

        [seq, ~] = loadRPSH5Sequence(filePath, targetT);

        X{end+1,1} = seq; %#ok<SAGROW>
        Y(end+1,1) = classLabels(c); %#ok<SAGROW>
    end
end

Y = categorical(Y);

disp("Loaded RPS instances:");
disp(numel(X));
tabulate(Y)

disp("Example input size:");
disp(size(X{1}));    % expected: 128 x 27 x 12 x 75