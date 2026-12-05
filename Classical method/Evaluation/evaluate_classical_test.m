%% Final evaluation of fixed classical method on test set

close all;
clc;

%% Test dataset paths

datasetRoot = "C:\Users\tegai\Documents\Master plan\courses\2nd year\second semester\Computer vision\project\Project\Fire and Smoke Segmentation.v1-raw-images.coco-segmentation\test";

testImageDir = datasetRoot;
testMaskDir  = fullfile(datasetRoot,"GT_TEST");

%% Semantic classes

classNames = ["Background","Fire","Smoke"];
labelIDs = [0 1 2];

%% Create test datastores

imdsTest = imageDatastore( ...
    testImageDir, ...
    FileExtensions=[".jpg",".jpeg"]);

pxdsTest = pixelLabelDatastore( ...
    testMaskDir, ...
    classNames, ...
    labelIDs, ...
    FileExtensions=".png");

fprintf("Test images: %d\n",numel(imdsTest.Files));
fprintf("Test masks:  %d\n",numel(pxdsTest.Files));

assert( ...
    numel(imdsTest.Files) == numel(pxdsTest.Files), ...
    "Test image and mask counts do not match.");

load("GlobalSmokeParameters.mat", ...
    "globalSmokeParameters");

load("ClassicalMethodSelection.mat", ...
    "classicalMethodSelection");

fprintf("Final classical method: %s\n", ...
    classicalMethodSelection.MethodName);

%% Evaluate complete test set

classicalTestResults = evaluateClassicalDataset( ...
    imdsTest, ...
    pxdsTest, ...
    globalSmokeParameters, ...
    classicalMethodSelection.UseActiveContour);

%% Display compact result table

disp(classicalTestResults(:,[ ...
    "imageName", ...
    "hasFire", ...
    "hasSmoke", ...
    "fireFM", ...
    "smokeFM", ...
    "foregroundFM", ...
    "processedSuccessfully"]));

%% Save results

save( ...
    "ClassicalTestResults.mat", ...
    "classicalTestResults", ...
    "globalSmokeParameters", ...
    "classicalMethodSelection");

writetable( ...
    classicalTestResults, ...
    "ClassicalTestResults.csv");

%% Test-set summary

validRows = classicalTestResults.processedSuccessfully;

validResults = classicalTestResults(validRows,:);

fprintf("\n========================================\n");
fprintf("CLASSICAL TEST-SET SUMMARY\n");
fprintf("Images evaluated: %d\n",height(validResults));
fprintf("Images failed: %d\n", ...
    nnz(~classicalTestResults.processedSuccessfully));

fireRows = validResults.hasFire;

if any(fireRows)

    fprintf("\nFire FM:\n");
    fprintf("Mean:   %.4f\n", ...
        mean(validResults.fireFM(fireRows)));

    fprintf("Median: %.4f\n", ...
        median(validResults.fireFM(fireRows)));

    fprintf("Minimum: %.4f\n", ...
        min(validResults.fireFM(fireRows)));

    fprintf("Maximum: %.4f\n", ...
        max(validResults.fireFM(fireRows)));
end

smokeRows = validResults.hasSmoke;

if any(smokeRows)

    fprintf("\nSmoke FM:\n");
    fprintf("Mean:   %.4f\n", ...
        mean(validResults.smokeFM(smokeRows)));

    fprintf("Median: %.4f\n", ...
        median(validResults.smokeFM(smokeRows)));

    fprintf("Minimum: %.4f\n", ...
        min(validResults.smokeFM(smokeRows)));

    fprintf("Maximum: %.4f\n", ...
        max(validResults.smokeFM(smokeRows)));
end

foregroundRows = validResults.hasForeground;

if any(foregroundRows)

    fprintf("\nForeground FM:\n");
    fprintf("Mean:   %.4f\n", ...
        mean(validResults.foregroundFM(foregroundRows)));

    fprintf("Median: %.4f\n", ...
        median(validResults.foregroundFM(foregroundRows)));

    fprintf("Minimum: %.4f\n", ...
        min(validResults.foregroundFM(foregroundRows)));

    fprintf("Maximum: %.4f\n", ...
        max(validResults.foregroundFM(foregroundRows)));
end

%% Best and worst smoke cases

smokeIndices = find( ...
    classicalTestResults.processedSuccessfully & ...
    classicalTestResults.hasSmoke);

if ~isempty(smokeIndices)

    smokeScores = ...
        classicalTestResults.smokeFM(smokeIndices);

    [bestSmokeFM,bestLocalIndex] = max(smokeScores);
    [worstSmokeFM,worstLocalIndex] = min(smokeScores);

    bestSmokeIndex = ...
        smokeIndices(bestLocalIndex);

    worstSmokeIndex = ...
        smokeIndices(worstLocalIndex);

    fprintf("\nBest smoke case:\n");
    fprintf("Index: %d\n",bestSmokeIndex);
    fprintf("FM: %.4f\n",bestSmokeFM);
    fprintf("File: %s\n", ...
        classicalTestResults.imageName(bestSmokeIndex));

    fprintf("\nWorst smoke case:\n");
    fprintf("Index: %d\n",worstSmokeIndex);
    fprintf("FM: %.4f\n",worstSmokeFM);
    fprintf("File: %s\n", ...
        classicalTestResults.imageName(worstSmokeIndex));
end

if ~isempty(smokeIndices)

    showClassicalCase( ...
        imdsTest, ...
        pxdsTest, ...
        bestSmokeIndex, ...
        globalSmokeParameters, ...
        classicalMethodSelection.UseActiveContour, ...
        sprintf("BEST CLASSICAL SMOKE CASE, FM = %.3f", ...
            bestSmokeFM));

    showClassicalCase( ...
        imdsTest, ...
        pxdsTest, ...
        worstSmokeIndex, ...
        globalSmokeParameters, ...
        classicalMethodSelection.UseActiveContour, ...
        sprintf("WORST CLASSICAL SMOKE CASE, FM = %.3f", ...
            worstSmokeFM));
end

%% Classical pixel-level confusion matrix

disp("Computing classical pixel-level confusion matrix...");

% Rows = true class
% Columns = predicted class
% Class order:
% 0 = Background
% 1 = Fire
% 2 = Smoke
C_classical = zeros(3,3);

numTestImages = numel(imdsTest.Files);

for idx = 1:numTestImages

    fprintf("Confusion matrix: image %d of %d\n", ...
        idx,numTestImages);

    %% Read image and ground truth
    I = readimage(imdsTest,idx);
    GT = readimage(pxdsTest,idx);

    %% Run the fixed validation-selected classical method
    [L,~,~] = classicalFireSmokeSegmentation( ...
        I, ...
        globalSmokeParameters, ...
        classicalMethodSelection.UseActiveContour);

    %% Convert categorical ground truth to numeric labels

    GTlabels = zeros(size(GT),"uint8");

    GTlabels(GT == "Fire") = 1;
    GTlabels(GT == "Smoke") = 2;

    % L already uses:
    % 0 = Background
    % 1 = Fire
    % 2 = Smoke
    PredLabels = uint8(L);

    %% Add this image's pixel counts to the total matrix

    C_image = confusionmat( ...
        GTlabels(:), ...
        PredLabels(:), ...
        "Order",uint8([0 1 2]));

    C_classical = C_classical + C_image;
end

classNamesCM = ["Background","Fire","Smoke"];

%% Display row-normalized confusion matrix

figure;

cmClassical = confusionchart( ...
    C_classical, ...
    classNamesCM, ...
    Normalization="row-normalized");

cmClassical.Title = ...
    "Classical Pixel-Level Confusion Matrix";

cmClassical.RowSummary = "row-normalized";
cmClassical.ColumnSummary = "column-normalized";

%% Print raw and normalized matrices

disp("Classical raw pixel confusion matrix:");
disp(array2table( ...
    C_classical, ...
    VariableNames=classNamesCM, ...
    RowNames=classNamesCM));

rowTotals = sum(C_classical,2);

C_classical_normalized = ...
    C_classical ./ max(rowTotals,1);

disp("Classical row-normalized confusion matrix:");
disp(array2table( ...
    C_classical_normalized, ...
    VariableNames=classNamesCM, ...
    RowNames=classNamesCM));

%% Save results

save( ...
    "ClassicalConfusionMatrix.mat", ...
    "C_classical", ...
    "C_classical_normalized", ...
    "classNamesCM");

exportgraphics( ...
    gcf, ...
    "ClassicalConfusionMatrix.png", ...
    Resolution=300);

disp("Classical confusion matrix completed and saved.");



%%=====Local Function====
function showClassicalCase( ...
    imds,pxds,index,globalSmokeParameters, ...
    useActiveContour,figureTitle)

    I = readimage(imds,index);
    GT = readimage(pxds,index);

    [L,fireMask,smokeMask,debug] = ...
        classicalFireSmokeSegmentation( ...
            I, ...
            globalSmokeParameters, ...
            useActiveContour);

    BW_fire = GT == "Fire";
    BW_smoke = GT == "Smoke";

    [~,~,~,~,~,FM_fire] = ...
        evaluation_segmentation( ...
            fireMask,BW_fire);

    [~,~,~,~,~,FM_smoke] = ...
        evaluation_segmentation( ...
            smokeMask,BW_smoke);

    labelColors = [
        0 0 0
        1 0 0
        0.5 0.5 0.5
    ];

    figure;
    tiledlayout(2,4, ...
        "TileSpacing","compact", ...
        "Padding","compact");

    nexttile;
    imshow(I);
    title("Original");

    nexttile;
    imshow(debug.GraySmooth);
    title("Gaussian grayscale");

    nexttile;
    imshow(debug.SmokeInitial);
    title("Smoke initialization");

    nexttile;
    imshow(smokeMask);
    title(sprintf("Smoke mask, FM = %.3f",FM_smoke));

    nexttile;
    imshow(label2rgb(GT,labelColors));
    title("Ground truth");

    nexttile;
    imshow(fireMask);
    title(sprintf("Fire mask, FM = %.3f",FM_fire));

    nexttile;
    imshow(label2rgb(L,labelColors));
    title("Final classical result");

    nexttile;
    imshowpair(smokeMask,BW_smoke);
    title("Smoke prediction vs GT");

    sgtitle(figureTitle);
end