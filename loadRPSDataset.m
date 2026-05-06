function [X, Y, filePaths] = loadRPSDataset(dataDir, targetT)
% loadRPSDataset
%
% Folder structure:
%   dataDir/
%     IdleSingleBranch/
%     PaperSingleBranch/
%     RockSingleBranch/
%     ScissorSingleBranch/
%
% Each .h5 file:
%   /tensor_rdm : 12 x 128 x 27 x T
%
% Output:
%   X{i} : 128 x 27 x 12 x targetT
%   Y(i) : categorical label
%   filePaths{i} : source h5 path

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
    Y = strings(0,1);
    filePaths = strings(0,1);

    for c = 1:numel(classFolders)
        folderPath = fullfile(dataDir, classFolders(c));

        if ~isfolder(folderPath)
            warning("Folder not found: %s", folderPath);
            continue;
        end

        files = dir(fullfile(folderPath, "*.h5"));

        fprintf("Class %-8s: %d files\n", classLabels(c), numel(files));

        for k = 1:numel(files)
            h5Path = fullfile(files(k).folder, files(k).name);

            try
                seq = loadOneRPSH5(h5Path, targetT);

                X{end+1,1} = seq; %#ok<AGROW>
                Y(end+1,1) = classLabels(c); %#ok<AGROW>
                filePaths(end+1,1) = string(h5Path); %#ok<AGROW>

            catch ME
                warning("Skipped file: %s\nReason: %s", h5Path, ME.message);
            end
        end
    end

    Y = categorical(Y);

    fprintf("\nLoaded %d instances\n", numel(X));
    tabulate(Y)

    if ~isempty(X)
        fprintf("Example input size:\n");
        disp(size(X{1}));
    end
end