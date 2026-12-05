function results = evaluateClassicalDataset( ...
    imds,pxds,globalSmokeParameters,useActiveContour,maxImages)

% evaluateClassicalDataset
%
% Evaluates the fixed classical fire/smoke segmentation pipeline
% on an imageDatastore and corresponding pixelLabelDatastore.
%
% Inputs:
%   imds                    imageDatastore
%   pxds                    pixelLabelDatastore
%   globalSmokeParameters   structure obtained from training
%   useActiveContour        true or false
%   maxImages               maximum number of images to evaluate
%
% Output:
%   results                 table containing per-image metrics

    if nargin < 4
        useActiveContour = false;
    end

    numImages = numel(imds.Files);

    if nargin < 5 || isempty(maxImages)
        maxImages = numImages;
    end

    maxImages = min(maxImages,numImages);

    %% Preallocate result variables

    imageIndex = (1:maxImages)';
    imageName = strings(maxImages,1);

    hasFire = false(maxImages,1);
    hasSmoke = false(maxImages,1);
    hasForeground = false(maxImages,1);

    firePixelCountGT = zeros(maxImages,1);
    smokePixelCountGT = zeros(maxImages,1);

    firePixelCountPred = zeros(maxImages,1);
    smokePixelCountPred = zeros(maxImages,1);

    fireCR = zeros(maxImages,1);
    fireCM = zeros(maxImages,1);
    fireFM = zeros(maxImages,1);

    smokeCR = zeros(maxImages,1);
    smokeCM = zeros(maxImages,1);
    smokeFM = zeros(maxImages,1);

    foregroundCR = zeros(maxImages,1);
    foregroundCM = zeros(maxImages,1);
    foregroundFM = zeros(maxImages,1);

    gtFireAreaPercent = zeros(maxImages,1);
    gtSmokeAreaPercent = zeros(maxImages,1);
    gtForegroundAreaPercent = zeros(maxImages,1);

    predFireAreaPercent = zeros(maxImages,1);
    predSmokeAreaPercent = zeros(maxImages,1);
    predForegroundAreaPercent = zeros(maxImages,1);

    processedSuccessfully = false(maxImages,1);
    processingMessage = strings(maxImages,1);

    %% Evaluate images

    for idx = 1:maxImages

        fprintf("Classical evaluation: image %d of %d\n", ...
            idx,maxImages);

        try
            %% Read image and ground truth

            I = readimage(imds,idx);
            GT = readimage(pxds,idx);

            imageName(idx) = string(getBaseName(imds.Files{idx}));

            BW_fire = GT == "Fire";
            BW_smoke = GT == "Smoke";
            BW_foreground = BW_fire | BW_smoke;

            hasFire(idx) = any(BW_fire,"all");
            hasSmoke(idx) = any(BW_smoke,"all");
            hasForeground(idx) = any(BW_foreground,"all");

            %% Run fixed classical segmentation

            [~,fireMask,smokeMask] = ...
                classicalFireSmokeSegmentation( ...
                    I, ...
                    globalSmokeParameters, ...
                    useActiveContour);

            foregroundMask = fireMask | smokeMask;

            %% Pixel counts

            firePixelCountGT(idx) = nnz(BW_fire);
            smokePixelCountGT(idx) = nnz(BW_smoke);

            firePixelCountPred(idx) = nnz(fireMask);
            smokePixelCountPred(idx) = nnz(smokeMask);

            %% Fire metrics

            [~,~,~,fireCR(idx),fireCM(idx),fireFM(idx)] = ...
                evaluation_segmentation( ...
                    fireMask, ...
                    BW_fire);

            %% Smoke metrics

            [~,~,~,smokeCR(idx),smokeCM(idx),smokeFM(idx)] = ...
                evaluation_segmentation( ...
                    smokeMask, ...
                    BW_smoke);

            %% Foreground metrics

            [~,~,~,foregroundCR(idx), ...
                foregroundCM(idx),foregroundFM(idx)] = ...
                evaluation_segmentation( ...
                    foregroundMask, ...
                    BW_foreground);

            %% Area percentages

            totalPixels = numel(BW_fire);

            gtFireAreaPercent(idx) = ...
                100*nnz(BW_fire)/totalPixels;

            gtSmokeAreaPercent(idx) = ...
                100*nnz(BW_smoke)/totalPixels;

            gtForegroundAreaPercent(idx) = ...
                100*nnz(BW_foreground)/totalPixels;

            predFireAreaPercent(idx) = ...
                100*nnz(fireMask)/totalPixels;

            predSmokeAreaPercent(idx) = ...
                100*nnz(smokeMask)/totalPixels;

            predForegroundAreaPercent(idx) = ...
                100*nnz(foregroundMask)/totalPixels;

            processedSuccessfully(idx) = true;
            processingMessage(idx) = "Completed";

        catch ME
            processedSuccessfully(idx) = false;
            processingMessage(idx) = string(ME.message);

            warning( ...
                "Image %d failed: %s", ...
                idx,ME.message);
        end
    end

    %% Create result table

    results = table( ...
        imageIndex, ...
        imageName, ...
        hasFire, ...
        hasSmoke, ...
        hasForeground, ...
        firePixelCountGT, ...
        smokePixelCountGT, ...
        firePixelCountPred, ...
        smokePixelCountPred, ...
        fireCR, ...
        fireCM, ...
        fireFM, ...
        smokeCR, ...
        smokeCM, ...
        smokeFM, ...
        foregroundCR, ...
        foregroundCM, ...
        foregroundFM, ...
        gtFireAreaPercent, ...
        gtSmokeAreaPercent, ...
        gtForegroundAreaPercent, ...
        predFireAreaPercent, ...
        predSmokeAreaPercent, ...
        predForegroundAreaPercent, ...
        processedSuccessfully, ...
        processingMessage);
end


function baseName = getBaseName(filePath)

    [~,baseName,~] = fileparts(filePath);
end

