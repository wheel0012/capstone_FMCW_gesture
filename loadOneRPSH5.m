function seq = loadOneRPSH5(h5Path, targetT)
% loadOneRPSH5
%
% Supports possible HDF5 dimension orders:
%   Python/h5py expected: 12 x 128 x 27 x T
%   MATLAB h5read possible: T x 27 x 128 x 12
%   Alternative: 12 x 27 x 128 x T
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
    % Convert tensor to canonical MATLAB training format:
    %   H x W x C x T = 128 x 27 x 12 x T
    % ------------------------------------------------------------

    if sz(1) == 12 && sz(2) == 128 && sz(3) == 27
        % Case A:
        %   tensor = 12 x 128 x 27 x T
        % -> seq    = 128 x 27 x 12 x T
        seq = permute(tensor, [2 3 1 4]);

    elseif sz(1) == 12 && sz(2) == 27 && sz(3) == 128
        % Case B:
        %   tensor = 12 x 27 x 128 x T
        % -> seq    = 128 x 27 x 12 x T
        seq = permute(tensor, [3 2 1 4]);

    elseif sz(4) == 12 && sz(3) == 128 && sz(2) == 27
        % Case C:
        %   tensor = T x 27 x 128 x 12
        % -> seq    = 128 x 27 x 12 x T
        seq = permute(tensor, [3 2 4 1]);

    elseif sz(4) == 12 && sz(2) == 128 && sz(3) == 27
        % Case D:
        %   tensor = T x 128 x 27 x 12
        % -> seq    = 128 x 27 x 12 x T
        seq = permute(tensor, [2 3 4 1]);

    else
        error("Unsupported tensor_rdm size: %s", mat2str(sz));
    end

    % Final sanity check
    if size(seq,1) ~= 128 || size(seq,2) ~= 27 || size(seq,3) ~= 12
        error("After permute, expected seq size 128 x 27 x 12 x T, got %s", mat2str(size(seq)));
    end

    % Normalize per instance
    seq = normalizeTo01(seq);

    % Fix sequence length
    seq = fixSequenceLength4D(seq, targetT);
end