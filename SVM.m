function results = SVM(dataDir, seed)
%SVM Train and evaluate a closed-set face identification model on ORL.
%   results = SVM() loads the ORL directory next to this function,
%   creates a reproducible 7/3 per-subject split, and trains a one-vs-all
%   multiclass linear SVM using fitcecoc.
%
%   results = SVM(dataDir, seed) lets you specify the dataset and seed.
%   Requires Image Processing and Statistics and Machine Learning Toolboxes.

    if nargin < 1 || isempty(dataDir)
        dataDir = fullfile(fileparts(mfilename('fullpath')), 'ORL');
    end
    if nargin < 2
        seed = 42;
    end
    validateattributes(seed, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    rng(seed, 'twister');

    numSubjects = 40;
    imagesPerSubject = 10;
    trainPerSubject = 7;
    imageHeight = 128;
    imageWidth = 128;
    blockSize = 8;
    numImages = numSubjects * imagesPerSubject;
    numFeatures = (imageHeight / blockSize) * (imageWidth / blockSize);

    X = zeros(numImages, numFeatures);
    y = zeros(numImages, 1);
    trainMask = false(numImages, 1);
    for subject = 1:numSubjects
        indices = (subject - 1) * imagesPerSubject + (1:imagesPerSubject);
        for imageNumber = 1:imagesPerSubject
            path = fullfile(dataDir, sprintf('s%d', subject), ...
                sprintf('%d.pgm', imageNumber));
            if exist(path, 'file') ~= 2
                error('SVM:MissingImage', 'Missing ORL image: %s', path);
            end
            row = indices(imageNumber);
            X(row, :) = BlockMean(imread(path), imageHeight, imageWidth, blockSize)';
            y(row) = subject;
        end
        order = randperm(imagesPerSubject, trainPerSubject);
        trainMask(indices(order)) = true;
    end
    testMask = ~trainMask;

    % Rows are observations and columns are features. ECOC resolves
    % binary learner scores into a single predicted multiclass identity.
    learner = templateSVM('KernelFunction', 'linear', ...
        'BoxConstraint', 1, 'Standardize', false);
    model = fitcecoc(X(trainMask, :), y(trainMask), ...
        'Learners', learner, 'Coding', 'onevsall');
    predictions = predict(model, X(testMask, :));
    truth = y(testMask);
    matrix = confusionmat(truth, predictions, 'Order', 1:numSubjects);

    tp = diag(matrix);
    predictedTotals = sum(matrix, 1)';
    trueTotals = sum(matrix, 2);
    precision = tp ./ max(predictedTotals, 1);
    recall = tp ./ max(trueTotals, 1);
    f1 = zeros(numSubjects, 1);
    valid = precision + recall > 0;
    f1(valid) = 2 .* precision(valid) .* recall(valid) ./ ...
        (precision(valid) + recall(valid));

    results = struct('model', model, 'seed', seed, ...
        'trainIndices', find(trainMask), 'testIndices', find(testMask), ...
        'trueLabels', truth, 'predictions', predictions, ...
        'accuracy', mean(predictions == truth), 'macroPrecision', mean(precision), ...
        'macroRecall', mean(recall), 'macroF1', mean(f1), ...
        'confusionMatrix', matrix);
    fprintf('Train/test images: %d/%d\n', nnz(trainMask), nnz(testMask));
    fprintf('Test accuracy: %.2f%%\n', 100 * results.accuracy);
    fprintf('Macro F1: %.4f\n', results.macroF1);
end
