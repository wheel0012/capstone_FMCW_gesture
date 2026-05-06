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