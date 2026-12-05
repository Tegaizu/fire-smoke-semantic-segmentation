%% Optimize classical smoke-segmentation parameters on training set
% Optimized parameters:
% 1. Dark-class Otsu threshold offset
% 2. Chan-Vese SmoothFactor
% 3. Chan-Vese ContractionBias

close all;
clc;

rng("default");

%% Fixed preprocessing parameters

params.FireMinArea = 20;

params.GrayGaussianSigma = 1.5;
params.MaxSmokeSaturation = 0.60;

params.SmokeOpeningRadius = 1;
params.SmokeClosingRadius = 6;
params.SmokeMinArea = 100;

%% Parameter grids

% Additive correction applied to the Otsu threshold.
% Negative values make the dark-class mask more selective.
thresholdOffsets = -0.20:0.025:0.10;

muValues = 0:0.5:1;

niValues = -1:0.2:1;

debugMode = false;

if debugMode
    thresholdOffsets = [-0.20 -0.15 -0.10 -0.05 0 0.05];
    muValues = [0 0.5 1];
    niValues = [-1 -0.5 0 0.5 1];
end

%% Select training images used in this run

numTrain = numel(imdsTrain.Files);

if debugMode
    maxImagesToProcess = 10;
else
    maxImagesToProcess = numTrain;
end

%% Preallocate result storage

imageIndex = nan(numTrain,1);
imageName = strings(numTrain,1);

hasSmoke = false(numTrain,1);
smokePixelCount = zeros(numTrain,1);

bestThresholdOffset = nan(numTrain,1);
bestAbsoluteThreshold = nan(numTrain,1);
bestMuSmoke = nan(numTrain,1);
bestNiSmoke = nan(numTrain,1);

bestOtsuFM = nan(numTrain,1);
bestSmokeFM = nan(numTrain,1);

bestSmokeCR = nan(numTrain,1);
bestSmokeCM = nan(numTrain,1);

processedSuccessfully = false(numTrain,1);
processingMessage = strings(numTrain,1);

storedRow = 0;
processedSmokeImages = 0;

%% Optimize smoke parameters image by image

for idx = 1:numTrain

    GT = readimage(pxdsTrain,idx);
    BW_smoke = GT == "Smoke";

    % Smoke parameters must only be optimized using images
    % that actually contain smoke ground truth.
    if ~any(BW_smoke,"all")
        continue;
    end

    processedSmokeImages = processedSmokeImages + 1;

    if processedSmokeImages > maxImagesToProcess
        break;
    end

    storedRow = storedRow + 1;

    imageIndex(storedRow) = idx;
    imageName(storedRow) = string( ...
        getBaseName(imdsTrain.Files{idx}));

    hasSmoke(storedRow) = true;
    smokePixelCount(storedRow) = nnz(BW_smoke);

    fprintf("\n========================================\n");
    fprintf("Smoke image %d — training index %d\n", ...
        processedSmokeImages,idx);
    fprintf("File: %s\n",imageName(storedRow));
    fprintf("GT smoke pixels: %d\n", ...
        smokePixelCount(storedRow));
        try
        %% Load image

        Ioriginal = readimage(imdsTrain,idx);
        I = im2double(Ioriginal);

        R = I(:,:,1);
        G = I(:,:,2);
        B = I(:,:,3);

        HSV = rgb2hsv(I);
        S = HSV(:,:,2);
        V = HSV(:,:,3);

        %% Fire initialization used only to exclude fire from smoke

        [~,fireInitialMask] = initializeFireMask( ...
            R,G,B,V,params.FireMinArea);

        %% Prepare grayscale image once

        grayImage = im2gray(I);

        graySmooth = imgaussfilt( ...
            grayImage, ...
            params.GrayGaussianSigma);

fprintf("\n=====================================\n");
fprintf("Image index = %d\n",idx);
fprintf("Smoke GT pixels = %d\n",nnz(BW_smoke));
fprintf("Gray mean = %.4f\n",mean(graySmooth(:)));

           
%% Initialize per-image optimum

imageBestFM = -inf;
imageBestCR = NaN;
imageBestCM = NaN;

imageBestThresholdOffset = NaN;
imageBestAbsoluteThreshold = NaN;

imageBestMu = NaN;
imageBestNi = NaN;

imageBestOtsuFM = NaN;
imageBestMethod = "";
                %% Search threshold factors

  %% Compute Otsu from candidate non-fire pixels only

validOtsuPixels = ...
    ~fireInitialMask & ...
    (S < params.MaxSmokeSaturation);

otsuValues = graySmooth(validOtsuPixels);

% Safety check in case the valid region is unexpectedly small.
if numel(otsuValues) < 100
    otsuValues = graySmooth(~fireInitialMask);
end

if numel(otsuValues) < 100
    otsuValues = graySmooth(:);
end

otsuValues = otsuValues(isfinite(otsuValues));

if isempty(otsuValues)
    error("No valid grayscale pixels are available for Otsu.");
end

Totsu = graythresh(otsuValues);

fprintf("Non-fire Otsu threshold = %.4f\n",Totsu);
fprintf("Pixels used by Otsu = %d\n",numel(otsuValues));

    for t = 1:numel(thresholdOffsets)

      thresholdOffset = thresholdOffsets(t);

            % Additive adjustment of the non-fire Otsu threshold
            Tsmoke = Totsu + thresholdOffset;

            % Keep threshold inside the valid grayscale interval
            Tsmoke = min(max(Tsmoke,0),1);

            % Smoke is represented by the darker grayscale class.
            smokeInitial = graySmooth < Tsmoke;

            % Exclude detected fire and strongly saturated pixels.
            smokeInitial = smokeInitial & ...
                ~fireInitialMask & ...
                (S < params.MaxSmokeSaturation);

            %% Morphological cleanup

            smokeInitial = imopen( ...
                smokeInitial, ...
                strel("disk",params.SmokeOpeningRadius));

            smokeInitial = imclose( ...
                smokeInitial, ...
                strel("disk",params.SmokeClosingRadius));

            smokeInitial = imfill(smokeInitial,"holes");

            smokeInitial = bwareaopen( ...
                smokeInitial, ...
                params.SmokeMinArea);

            % Some threshold factors can produce an empty mask.
fprintf( ...
    "Offset %+.3f, threshold %.4f --> mask = %d pixels\n", ...
    thresholdOffset,Tsmoke,nnz(smokeInitial));

if ~any(smokeInitial,"all")
    continue;
end

[currentTP,currentFP,currentFN, ...
    currentOtsuCR,currentOtsuCM,currentOtsuFM] = ...
    evaluation_segmentation( ...
        smokeInitial, ...
        BW_smoke);

if ~isfinite(currentOtsuFM)
    currentOtsuFM = 0;
end

fprintf( ...
    "Offset %+.3f, threshold %.4f --> Otsu FM = %.4f\n", ...
    thresholdOffset,Tsmoke,currentOtsuFM);

%% Consider Otsu initialization itself as a candidate result

if currentOtsuFM > imageBestFM

    imageBestFM = currentOtsuFM;
    imageBestCR = currentOtsuCR;
    imageBestCM = currentOtsuCM;

    imageBestThresholdOffset = thresholdOffset;
    imageBestAbsoluteThreshold = Tsmoke;

    % NaN means active contour was not selected.
    imageBestMu = NaN;
    imageBestNi = NaN;

    imageBestOtsuFM = currentOtsuFM;
    imageBestMethod = "Otsu only";
end

                       %% Search Chan-Vese parameters

            for m = 1:numel(muValues)

                for n = 1:numel(niValues)

                    currentMu = muValues(m);
                    currentNi = niValues(n);

                    candidateMask = activecontour( ...
                        graySmooth, ...
                        smokeInitial, ...
                        "Chan-Vese", ...
                        "SmoothFactor",currentMu, ...
                        "ContractionBias",currentNi);

                    candidateMask = ...
                        imfill(candidateMask,"holes");

                    candidateMask = bwareaopen( ...
                        candidateMask, ...
                        params.SmokeMinArea);

                    [~,~,~,candidateCR,candidateCM,candidateFM] = ...
                        evaluation_segmentation( ...
                            candidateMask, ...
                            BW_smoke);
                    if ~isfinite(candidateFM)
                     candidateFM = 0;
                    end


if candidateFM > imageBestFM

    imageBestFM = candidateFM;
    imageBestCR = candidateCR;
    imageBestCM = candidateCM;

    imageBestThresholdOffset = thresholdOffset;
    imageBestAbsoluteThreshold = Tsmoke;

    imageBestMu = currentMu;
    imageBestNi = currentNi;

    imageBestOtsuFM = currentOtsuFM;
    imageBestMethod = "Otsu + active contour";
end
                end
            end
     end


%% Store optimum for this image

if isfinite(imageBestFM)

    bestThresholdOffset(storedRow) = ...
        imageBestThresholdOffset;

    bestAbsoluteThreshold(storedRow) = ...
        imageBestAbsoluteThreshold;

    bestMuSmoke(storedRow) = imageBestMu;
    bestNiSmoke(storedRow) = imageBestNi;

    bestOtsuFM(storedRow) = imageBestOtsuFM;
    bestSmokeFM(storedRow) = imageBestFM;

    bestSmokeCR(storedRow) = imageBestCR;
    bestSmokeCM(storedRow) = imageBestCM;

    processedSuccessfully(storedRow) = true;
    processingMessage(storedRow) = imageBestMethod;

    fprintf("\nBest result for this image:\n");
    fprintf("Best threshold offset: %+.3f\n", ...
        imageBestThresholdOffset);

    if imageBestThresholdOffset == min(thresholdOffsets) || ...
        imageBestThresholdOffset == max(thresholdOffsets)

    fprintf("Warning: optimum is at the edge of the threshold grid.\n");
   end

    fprintf("Final grayscale threshold: %.4f\n", ...
        imageBestAbsoluteThreshold);

    fprintf("Best method: %s\n",imageBestMethod);

    if imageBestMethod == "Otsu + active contour"

        fprintf("Best SmoothFactor: %.2f\n", ...
            imageBestMu);

        fprintf("Best ContractionBias: %.2f\n", ...
            imageBestNi);
    end

    fprintf("Otsu initialization FM: %.4f\n", ...
        imageBestOtsuFM);

    fprintf("Best final FM: %.4f\n", ...
        imageBestFM);

else
    processingMessage(storedRow) = ...
        "No valid nonempty initialization";
end

            catch ME

        processedSuccessfully(storedRow) = false;
        processingMessage(storedRow) = string(ME.message);

        warning( ...
            "Image %d failed: %s", ...
            idx,ME.message);
        end
end

%% Debug summary

fprintf("\n========================================\n");
fprintf("TRAINING OPTIMIZATION SUMMARY\n");
fprintf("Smoke images processed: %d\n",storedRow);
fprintf("Successfully processed: %d\n", ...
    nnz(processedSuccessfully(1:storedRow)));

fprintf("Images with zero final FM: %d\n", ...
    nnz(bestSmokeFM(1:storedRow) == 0));

%% Trim unused rows

validRows = 1:storedRow;

imageIndex = imageIndex(validRows);
imageName = imageName(validRows);

hasSmoke = hasSmoke(validRows);
smokePixelCount = smokePixelCount(validRows);

bestThresholdOffset = bestThresholdOffset(validRows);
bestAbsoluteThreshold = bestAbsoluteThreshold(validRows);
bestMuSmoke = bestMuSmoke(validRows);
bestNiSmoke = bestNiSmoke(validRows);

bestOtsuFM = bestOtsuFM(validRows);
bestSmokeFM = bestSmokeFM(validRows);

bestSmokeCR = bestSmokeCR(validRows);
bestSmokeCM = bestSmokeCM(validRows);

processedSuccessfully = processedSuccessfully(validRows);
processingMessage = processingMessage(validRows);

%% Create results table

smokeOptimizationResults = table( ...
    imageIndex, ...
    imageName, ...
    hasSmoke, ...
    smokePixelCount, ...
    bestThresholdOffset, ...
    bestAbsoluteThreshold, ...
    bestMuSmoke, ...
    bestNiSmoke, ...
    bestOtsuFM, ...
    bestSmokeFM, ...
    bestSmokeCR, ...
    bestSmokeCM, ...
    processedSuccessfully, ...
    processingMessage);

disp(smokeOptimizationResults);

save( ...
    "SmokeTrainingOptimizationResults.mat", ...
    "smokeOptimizationResults", ...
    "thresholdOffsets", ...
    "muValues", ...
    "niValues", ...
    "params");

writetable( ...
    smokeOptimizationResults, ...
    "SmokeTrainingOptimizationResults.csv");

if debugMode
    disp("Debug run completed. Global parameters were not calculated.");
    return;
end
%% Derive global parameter values

successfulRows = ...
    smokeOptimizationResults.processedSuccessfully & ...
    isfinite(smokeOptimizationResults.bestSmokeFM);

validResults = ...
    smokeOptimizationResults(successfulRows,:);

if isempty(validResults)
    error("No smoke-containing image was optimized successfully.");
end

%% Global threshold offset

globalSmokeThresholdOffset = ...
    median(validResults.bestThresholdOffset);

fprintf("\n========================================\n");
fprintf("GLOBAL SMOKE PARAMETERS\n");

fprintf("Threshold offset: %+.3f\n", ...
    globalSmokeThresholdOffset);

%% Images where active contour improved the result

activeContourRows = ...
    validResults.processingMessage == ...
    "Otsu + active contour" & ...
    isfinite(validResults.bestMuSmoke) & ...
    isfinite(validResults.bestNiSmoke);

otsuOnlyRows = ...
    validResults.processingMessage == "Otsu only";

%% Count selected methods
numActiveContour = nnz(activeContourRows);
numOtsuOnly = nnz(otsuOnlyRows);
numValidImages = height(validResults);

activeContourPercentage = ...
    100*numActiveContour/numValidImages;

otsuOnlyPercentage = ...
    100*numOtsuOnly/numValidImages;

fprintf("\nMethod selected during training optimization:\n");

fprintf("Otsu only: %d images, %.1f%%\n", ...
    numOtsuOnly,otsuOnlyPercentage);

fprintf("Otsu + active contour: %d images, %.1f%%\n", ...
    numActiveContour,activeContourPercentage);

%% Global active-contour parameters

if any(activeContourRows)

    globalMuSmoke = mode( ...
        validResults.bestMuSmoke(activeContourRows));

    globalNiSmoke = mode( ...
        validResults.bestNiSmoke(activeContourRows));

else
    globalMuSmoke = NaN;
    globalNiSmoke = NaN;

    warning( ...
        "Active contour was not selected for any training image.");
end

fprintf("\nActive-contour parameters:\n");

if isfinite(globalMuSmoke)

    fprintf("SmoothFactor: %.3f\n",globalMuSmoke);
    fprintf("ContractionBias: %.3f\n",globalNiSmoke);

else
    fprintf("No global active-contour parameters available.\n");
end

%% Training optimization statistics

fprintf("\nTraining optimum smoke FM:\n");

fprintf("Mean:    %.4f\n", ...
    mean(validResults.bestSmokeFM));

fprintf("Median:  %.4f\n", ...
    median(validResults.bestSmokeFM));

fprintf("Minimum: %.4f\n", ...
    min(validResults.bestSmokeFM));

fprintf("Maximum: %.4f\n", ...
    max(validResults.bestSmokeFM));

fprintf("Zero-FM images: %d\n", ...
    nnz(validResults.bestSmokeFM == 0));

positiveFMRows = validResults.bestSmokeFM > 0;

if any(positiveFMRows)

    fprintf("\nSmoke FM excluding zero-overlap failures:\n");

    fprintf("Mean:   %.4f\n", ...
        mean(validResults.bestSmokeFM(positiveFMRows)));

    fprintf("Median: %.4f\n", ...
        median(validResults.bestSmokeFM(positiveFMRows)));
end

%% Store global parameters

globalSmokeParameters = struct;

globalSmokeParameters.ThresholdOffset = ...
    globalSmokeThresholdOffset;

globalSmokeParameters.SmoothFactor = ...
    globalMuSmoke;

globalSmokeParameters.ContractionBias = ...
    globalNiSmoke;

globalSmokeParameters.GrayGaussianSigma = ...
    params.GrayGaussianSigma;

globalSmokeParameters.MaxSmokeSaturation = ...
    params.MaxSmokeSaturation;

globalSmokeParameters.OpeningRadius = ...
    params.SmokeOpeningRadius;

globalSmokeParameters.ClosingRadius = ...
    params.SmokeClosingRadius;

globalSmokeParameters.MinArea = ...
    params.SmokeMinArea;

globalSmokeParameters.ActiveContourUsagePercentage = ...
    activeContourPercentage;

globalSmokeParameters.OtsuOnlyUsagePercentage = ...
    otsuOnlyPercentage;

globalSmokeParameters.NumberTrainingSmokeImages = ...
    numValidImages;

save( ...
    "GlobalSmokeParameters.mat", ...
    "globalSmokeParameters", ...
    "validResults");

fprintf("\nGlobal smoke parameters saved successfully.\n");


%% =================== local function ==============
function baseName = getBaseName(filePath)

    [~,baseName,~] = fileparts(filePath);
end


function [fireFeature,fireMask] = initializeFireMask(R,G,B,V,minArea)

    fireFeature = mat2gray((R-B).*V);

    Tfire = graythresh(fireFeature);
    fireMask = imbinarize(fireFeature,Tfire);

    fireMask = fireMask & (R > G) & (G >= B);
    fireMask = bwareaopen(fireMask,minArea);
    fireMask = imfill(fireMask,"holes");
end