function features = BlockMean(image, height, width, blockSize)
%BLOCKMEAN Extract min-max normalized non-overlapping block means.
%   Output is a column vector in row-major block order. The SVM learns
%   its own intercept; a constant bias feature is not required.

    validateattributes(image, {'numeric', 'logical'}, {'2d', 'nonempty'});
    validateattributes(height, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(width, {'numeric'}, {'scalar', 'integer', 'positive'});
    validateattributes(blockSize, {'numeric'}, {'scalar', 'integer', 'positive'});
    if mod(height, blockSize) ~= 0 || mod(width, blockSize) ~= 0
        error('BlockMean:InvalidDimensions', ...
            'Image dimensions must be divisible by the block size.');
    end

    resized = double(imresize(image, [height width], 'bicubic'));
    features = zeros((height / blockSize) * (width / blockSize), 1);
    index = 1;
    for row = 1:blockSize:height
        for col = 1:blockSize:width
            patch = resized(row:row + blockSize - 1, col:col + blockSize - 1);
            features(index) = mean(patch(:));
            index = index + 1;
        end
    end

    minimum = min(features);
    span = max(features) - minimum;
    if span == 0
        features(:) = 0;
    else
        features = (features - minimum) / span;
    end
end
