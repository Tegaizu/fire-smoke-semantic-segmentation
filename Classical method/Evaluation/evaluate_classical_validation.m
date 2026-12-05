%% Evaluate fixed classical pipelines on validation set

close all;
clc;

load("GlobalSmokeParameters.mat","globalSmokeParameters");

numVal = numel(imdsVal.Files);

imageName = strings(numVal,1);

hasFire = false(numVal,1);
hasSmoke = false(numVal,1);

fireFM_Otsu = nan(numVal,1);
smokeFM_Otsu = nan(numVal,1);
foregroundFM_Otsu = nan(numVal,1);

fireFM_AC = nan(numVal,1);
smokeFM_AC = nan(numVal,1);
foregroundFM_AC = nan(numVal,1);

fireCR_Otsu = nan(numVal,1);
fireCM_Otsu = nan(numVal,1);
smokeCR_Otsu = nan(numVal,1);
smokeCM_Otsu = nan(numVal,1);

fireCR_AC = nan(numVal,1);
fireCM_AC = nan(numVal,1);
smokeCR_AC = nan(numVal,1);
smokeCM_AC = nan(numVal,1);

processedSuccessfully = false(numVal,1);
processingMessage = strings(numVal,1);

for idx = 1:numVal

    fprintf("Validation image %d of %d\n",idx,numVal);

    try
        I = readimage(imdsVal,idx);
        GT = readimage(pxdsVal,idx);

        imageName(idx) = string(getBaseName(imdsVal.Files{idx}));

        BW_fire = GT == "Fire";
        BW_smoke = GT == "Smoke";
        BW_foreground = BW_fire | BW_smoke;

        hasFire(idx) = any(BW_fire,"all");
        hasSmoke(idx) = any(BW_smoke,"all");

        %% Candidate A: Otsu only

        [~,fireMaskOtsu,smokeMaskOtsu] = ...
            classicalFireSmokeSegmentation( ...
                I,globalSmokeParameters,false);

        foregroundMaskOtsu = ...
            fireMaskOtsu | smokeMaskOtsu;

        [~,~,~,fireCR_Otsu(idx),fireCM_Otsu(idx), ...
            fireFM_Otsu(idx)] = ...
            evaluation_segmentation( ...
                fireMaskOtsu,BW_fire);

        [~,~,~,smokeCR_Otsu(idx),smokeCM_Otsu(idx), ...
            smokeFM_Otsu(idx)] = ...
            evaluation_segmentation( ...
                smokeMaskOtsu,BW_smoke);

        [~,~,~,~,~,foregroundFM_Otsu(idx)] = ...
            evaluation_segmentation( ...
                foregroundMaskOtsu,BW_foreground);

        %% Candidate B: Otsu + active contour

        [~,fireMaskAC,smokeMaskAC] = ...
            classicalFireSmokeSegmentation( ...
                I,globalSmokeParameters,true);

        foregroundMaskAC = fireMaskAC | smokeMaskAC;

        [~,~,~,fireCR_AC(idx),fireCM_AC(idx), ...
            fireFM_AC(idx)] = ...
            evaluation_segmentation( ...
                fireMaskAC,BW_fire);

        [~,~,~,smokeCR_AC(idx),smokeCM_AC(idx), ...
            smokeFM_AC(idx)] = ...
            evaluation_segmentation( ...
                smokeMaskAC,BW_smoke);

        [~,~,~,~,~,foregroundFM_AC(idx)] = ...
            evaluation_segmentation( ...
                foregroundMaskAC,BW_foreground);

        processedSuccessfully(idx) = true;
        processingMessage(idx) = "Completed";

    catch ME
        processingMessage(idx) = string(ME.message);
        warning("Validation image %d failed: %s",idx,ME.message);
    end
end

function baseName = getBaseName(filePath)
    [~,baseName,~] = fileparts(filePath);
end

validationResults = table( ...
    imageName, ...
    hasFire, ...
    hasSmoke, ...
    fireFM_Otsu, ...
    smokeFM_Otsu, ...
    foregroundFM_Otsu, ...
    fireFM_AC, ...
    smokeFM_AC, ...
    foregroundFM_AC, ...
    fireCR_Otsu, ...
    fireCM_Otsu, ...
    smokeCR_Otsu, ...
    smokeCM_Otsu, ...
    fireCR_AC, ...
    fireCM_AC, ...
    smokeCR_AC, ...
    smokeCM_AC, ...
    processedSuccessfully, ...
    processingMessage);

disp(validationResults);

save( ...
    "ClassicalValidationResults.mat", ...
    "validationResults", ...
    "globalSmokeParameters");

writetable( ...
    validationResults, ...
    "ClassicalValidationResults.csv");

validRows = validationResults.processedSuccessfully;

valid = validationResults(validRows,:);

smokeRows = valid.hasSmoke;

meanSmokeOtsu = mean( ...
    valid.smokeFM_Otsu(smokeRows));

meanSmokeAC = mean( ...
    valid.smokeFM_AC(smokeRows));

medianSmokeOtsu = median( ...
    valid.smokeFM_Otsu(smokeRows));

medianSmokeAC = median( ...
    valid.smokeFM_AC(smokeRows));

foregroundRows = valid.hasFire | valid.hasSmoke;

meanForegroundOtsu = mean( ...
    valid.foregroundFM_Otsu(foregroundRows));

meanForegroundAC = mean( ...
    valid.foregroundFM_AC(foregroundRows));

fprintf("\nVALIDATION COMPARISON\n");

fprintf("\nSmoke FM:\n");
fprintf("Otsu only mean:       %.4f\n",meanSmokeOtsu);
fprintf("Otsu + AC mean:       %.4f\n",meanSmokeAC);
fprintf("Otsu only median:     %.4f\n",medianSmokeOtsu);
fprintf("Otsu + AC median:     %.4f\n",medianSmokeAC);

fprintf("\nForeground FM:\n");
fprintf("Otsu only mean:       %.4f\n",meanForegroundOtsu);
fprintf("Otsu + AC mean:       %.4f\n",meanForegroundAC);

if meanSmokeAC > meanSmokeOtsu
    selectedUseActiveContour = true;
    selectedMethod = "Otsu + active contour";
else
    selectedUseActiveContour = false;
    selectedMethod = "Otsu only";
end

fprintf("\nSelected final classical method: %s\n", ...
    selectedMethod);

classicalMethodSelection = struct;

classicalMethodSelection.UseActiveContour = ...
    selectedUseActiveContour;

classicalMethodSelection.MethodName = ...
    selectedMethod;

classicalMethodSelection.MeanSmokeFMOtsu = ...
    meanSmokeOtsu;

classicalMethodSelection.MeanSmokeFMActiveContour = ...
    meanSmokeAC;

save( ...
    "ClassicalMethodSelection.mat", ...
    "classicalMethodSelection");

