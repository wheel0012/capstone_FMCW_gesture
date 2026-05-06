function tf = hasH5Dataset(filePath, datasetName)
    info = h5info(filePath);
    names = "/" + string({info.Datasets.Name});
    tf = any(names == datasetName);
end