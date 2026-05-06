function [gestureID, sessionID, instanceID] = parseSoliFilename(fileName)
    % Expected format:
    % [gesture ID]_[session ID]_[instance ID].h5
    %
    % Example:
    % 9_9_6.h5

    [~, name, ~] = fileparts(fileName);
    parts = split(name, "_");

    if numel(parts) ~= 3
        error("Invalid filename format: %s", fileName);
    end

    gestureID = str2double(parts{1});
    sessionID = str2double(parts{2});
    instanceID = str2double(parts{3});
end