%% Evaluate trained DeepLabv3+ on test set

clear;
close all;
clc;

setup_project;

%% Load trained network

modelPath = fullfile(projectRoot, ...
    "DeepLabv3+", ...
    "DeepLabV3Plus_ResNet50_30epoch_FireSmoke.mat");

load(modelPath, ...
    "trainedNet", ...
    "classNames", ...
    "imageSize");

%% Test dataset paths

datasetRoot = fullfile(projectRoot,"test");

testImageDir = datasetRoot;
testMaskDir = fullfile(datasetRoot,"GT_TEST");


%% Semantic classes
classNames = ["Background","Fire","Smoke"];
labelIDs = [0 1 2];

%% Test image datastore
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

assert(numel(imdsTest.Files) == numel(pxdsTest.Files), ...
    "Test image and mask counts do not match.");

%% Prediction output folder
predictionFolder = fullfile(datasetRoot,"Predictions_DeepLab");

if ~isfolder(predictionFolder)
    mkdir(predictionFolder);
end

% To avoid mixing old and new predictions
oldPredictions = dir(fullfile(predictionFolder,"*.png"));

for k = 1:numel(oldPredictions)
    delete(fullfile(oldPredictions(k).folder,oldPredictions(k).name));
end

%% Run semantic segmentation on test images
disp("Running DeepLabv3+ inference on test set...");

pxdsPred = semanticseg( ...
    imdsTest, ...
    trainedNet, ...
    Classes=classNames, ...
    MiniBatchSize=4, ...
    WriteLocation=predictionFolder, ...
    ExecutionEnvironment="auto");

disp("Test-set inference completed.");

%% Visual inspection of test predictions
numSamples = min(6,numel(imdsTest.Files));
indices = 1:numSamples;

labelColors = [
    0.0 0.0 0.0      % Background
    1.0 0.0 0.0      % Fire
    0.5 0.5 0.5      % Smoke
];

figure;
tiledlayout(numSamples,4, ...
    TileSpacing="compact", ...
    Padding="compact");

for k = 1:numSamples

    idx = indices(k);

    I = readimage(imdsTest,idx);
    GT = readimage(pxdsTest,idx);
    Pred = readimage(pxdsPred,idx);

    nexttile;
    imshow(I);
    title("Image");

    nexttile;
    imshow(label2rgb(GT,labelColors));
    title("Ground truth");

    nexttile;
    imshow(label2rgb(Pred,labelColors));
    title("Prediction");

    nexttile;
    overlay = labeloverlay( ...
        I, ...
        Pred, ...
        Colormap=labelColors, ...
        Transparency=0.5);

    imshow(overlay);
    title("Predicted overlay");
end

Lpred = zeros(size(Pred),"uint8");
Lpred(Pred == "Fire") = 1;
Lpred(Pred == "Smoke") = 2;

overlay = labeloverlay(I,Lpred, ...
    Colormap=[1 0 0; 0.5 0.5 0.5], ...
    Transparency=0.5);

%% Standard semantic-segmentation metrics
metricsDL = evaluateSemanticSegmentation( ...
    pxdsPred, ...
    pxdsTest, ...
    Verbose=true);

disp("Dataset-level metrics:");
disp(metricsDL.DataSetMetrics);

disp("Class-level metrics:");
disp(metricsDL.ClassMetrics);

disp("Confusion matrix:");
disp(metricsDL.ConfusionMatrix);

disp("Normalized confusion matrix:");
disp(metricsDL.NormalizedConfusionMatrix);

save("DeepLab_Test_Metrics.mat", ...
    "metricsDL", ...
    "pxdsPred");

%% Pixel-level confusion matrix
figure;

confusionchart( ...
    metricsDL.ConfusionMatrix.Variables, ...
    classNames, ...
    Normalization="row-normalized");

title("DeepLabv3+ Pixel-Level Confusion Matrix");

% C = table2array(metricsDL.ConfusionMatrix);
% 
% figure;
% confusionchart(C,classNames, ...
%     Normalization="row-normalized");
% 
% title("DeepLabv3+ Pixel-Level Confusion Matrix");

%% Per-image F-measure and area analysis
numTest = numel(imdsTest.Files);

imageName = strings(numTest,1);

FM_Fire = zeros(numTest,1);
FM_Smoke = zeros(numTest,1);
FM_Foreground = zeros(numTest,1);

GT_FireAreaPercent = zeros(numTest,1);
Pred_FireAreaPercent = zeros(numTest,1);

GT_SmokeAreaPercent = zeros(numTest,1);
Pred_SmokeAreaPercent = zeros(numTest,1);

GT_TotalAreaPercent = zeros(numTest,1);
Pred_TotalAreaPercent = zeros(numTest,1);

for k = 1:numTest

    GT = readimage(pxdsTest,k);
    Pred = readimage(pxdsPred,k);

    [~,name,~] = fileparts(imdsTest.Files{k});
    imageName(k) = string(name);

    %% Fire masks
    gtFire = GT == "Fire";
    predFire = Pred == "Fire";

    FM_Fire(k) = calculateFMeasure(predFire,gtFire);

    %% Smoke masks
    gtSmoke = GT == "Smoke";
    predSmoke = Pred == "Smoke";

    FM_Smoke(k) = calculateFMeasure(predSmoke,gtSmoke);

    %% Combined foreground
    gtForeground = gtFire | gtSmoke;
    predForeground = predFire | predSmoke;

    FM_Foreground(k) = calculateFMeasure( ...
        predForeground, ...
        gtForeground);

    %% Area percentages
    numberOfPixels = numel(GT);

    GT_FireAreaPercent(k) = ...
        100*nnz(gtFire)/numberOfPixels;

    Pred_FireAreaPercent(k) = ...
        100*nnz(predFire)/numberOfPixels;

    GT_SmokeAreaPercent(k) = ...
        100*nnz(gtSmoke)/numberOfPixels;

    Pred_SmokeAreaPercent(k) = ...
        100*nnz(predSmoke)/numberOfPixels;

    GT_TotalAreaPercent(k) = ...
        100*nnz(gtForeground)/numberOfPixels;

    Pred_TotalAreaPercent(k) = ...
        100*nnz(predForeground)/numberOfPixels;
end

%% Save Results
resultsDL = table( ...
    imageName, ...
    FM_Fire, ...
    FM_Smoke, ...
    FM_Foreground, ...
    GT_FireAreaPercent, ...
    Pred_FireAreaPercent, ...
    GT_SmokeAreaPercent, ...
    Pred_SmokeAreaPercent, ...
    GT_TotalAreaPercent, ...
    Pred_TotalAreaPercent);

disp(resultsDL);

writetable(resultsDL,"DeepLab_Test_PerImage_Results.csv");

save("DeepLab_Test_PerImage_Results.mat","resultsDL");

%% Helper function

function FM = calculateFMeasure(prediction,groundTruth)

    prediction = logical(prediction);
    groundTruth = logical(groundTruth);

    TP = nnz(prediction & groundTruth);
    FP = nnz(prediction & ~groundTruth);
    FN = nnz(~prediction & groundTruth);

    %% Case 1: class absent in both GT and prediction
    % The absence was correctly predicted.
    if TP == 0 && FP == 0 && FN == 0
        FM = 1;
        return;
    end

    %% Case 2: no correctly detected pixels
    % This covers:
    % - GT exists, but prediction is empty
    % - GT is empty, but false-positive prediction exists
    % - prediction and GT do not overlap
    if TP == 0
        FM = 0;
        return;
    end

    %% Lecture definitions
    CM = TP / (TP + FN);   % Completeness / Recall
    CR = TP / (TP + FP);   % Correctness / Precision

    denominator = CM + CR;

    if denominator == 0
        FM = 0;
    else
        FM = 2 * CM * CR / denominator;
    end
end

%% F-measure summary
meanFMFire = mean(resultsDL.FM_Fire);
stdFMFire  = std(resultsDL.FM_Fire);

meanFMSmoke = mean(resultsDL.FM_Smoke);
stdFMSmoke  = std(resultsDL.FM_Smoke);

meanFMForeground = mean(resultsDL.FM_Foreground);
stdFMForeground  = std(resultsDL.FM_Foreground);

fprintf("Fire FM:       mean = %.4f, std = %.4f\n", ...
    meanFMFire,stdFMFire);

fprintf("Smoke FM:      mean = %.4f, std = %.4f\n", ...
    meanFMSmoke,stdFMSmoke);

fprintf("Foreground FM: mean = %.4f, std = %.4f\n", ...
    meanFMForeground,stdFMForeground);

firePresent = resultsDL.GT_FireAreaPercent > 0;
smokePresent = resultsDL.GT_SmokeAreaPercent > 0;

meanFMFirePresent = mean(resultsDL.FM_Fire(firePresent));
meanFMSmokePresent = mean(resultsDL.FM_Smoke(smokePresent));

fprintf("Fire FM where fire exists:   %.4f\n",meanFMFirePresent);
fprintf("Smoke FM where smoke exists: %.4f\n",meanFMSmokePresent);

%% F-measure boxplot
FMdata = [
    resultsDL.FM_Fire
    resultsDL.FM_Smoke
    resultsDL.FM_Foreground
];

FMgroups = [
    repmat("Fire",height(resultsDL),1)
    repmat("Smoke",height(resultsDL),1)
    repmat("Foreground",height(resultsDL),1)
];

figure;
boxchart(categorical(FMgroups),FMdata);
ylabel("F-measure");
title("DeepLabv3+ F-measure Distribution on Test Set");
ylim([0 1.05]);
grid on;

figure;
histogram(resultsDL.FM_Fire,10);
xlabel("Fire F-measure");
ylabel("Number of images");
title("Distribution of Fire F-measure");
xlim([0 1]);
grid on;

figure;
histogram(resultsDL.FM_Smoke,10);
xlabel("Smoke F-measure");
ylabel("Number of images");
title("Distribution of Smoke F-measure");
xlim([0 1]);
grid on;

figure;
histogram(resultsDL.FM_Foreground,10);
xlabel("Foreground F-measure");
ylabel("Number of images");
title("Distribution of Foreground F-measure");
xlim([0 1]);
grid on;

%% Ground-truth versus predicted area
figure;
scatter( ...
    resultsDL.GT_TotalAreaPercent, ...
    resultsDL.Pred_TotalAreaPercent, ...
    60, ...
    "filled");

hold on;

maximumArea = max([ ...
    resultsDL.GT_TotalAreaPercent; ...
    resultsDL.Pred_TotalAreaPercent]);

plot([0 maximumArea],[0 maximumArea],"--",LineWidth=1.5);

xlabel("Ground-truth foreground area (%)");
ylabel("Predicted foreground area (%)");
title("Ground-Truth vs Predicted Foreground Area");
axis equal;
xlim([0 maximumArea]);
ylim([0 maximumArea]);
grid on;

resultsDL.FireAreaError = ...
    resultsDL.Pred_FireAreaPercent - ...
    resultsDL.GT_FireAreaPercent;

resultsDL.SmokeAreaError = ...
    resultsDL.Pred_SmokeAreaPercent - ...
    resultsDL.GT_SmokeAreaPercent;

resultsDL.TotalAreaError = ...
    resultsDL.Pred_TotalAreaPercent - ...
    resultsDL.GT_TotalAreaPercent;

fprintf("Mean absolute fire-area error: %.3f%%\n", ...
    mean(abs(resultsDL.FireAreaError)));

fprintf("Mean absolute smoke-area error: %.3f%%\n", ...
    mean(abs(resultsDL.SmokeAreaError)));

fprintf("Mean absolute foreground-area error: %.3f%%\n", ...
    mean(abs(resultsDL.TotalAreaError)));

[bestFM,bestIndex] = max(resultsDL.FM_Foreground);
[worstFM,worstIndex] = min(resultsDL.FM_Foreground);

fprintf("Best case:  %s, FM = %.4f\n", ...
    resultsDL.imageName(bestIndex),bestFM);

fprintf("Worst case: %s, FM = %.4f\n", ...
    resultsDL.imageName(worstIndex),worstFM);

showSegmentationCase( ...
    imdsTest,pxdsTest,pxdsPred,bestIndex, ...
    sprintf("Best Test Case — FM = %.3f",bestFM));

showSegmentationCase( ...
    imdsTest,pxdsTest,pxdsPred,worstIndex, ...
    sprintf("Worst Test Case — FM = %.3f",worstFM));

function showSegmentationCase(imds,pxdsGT,pxdsPred,index,figureTitle)

    I = readimage(imds,index);
    GT = readimage(pxdsGT,index);
    Pred = readimage(pxdsPred,index);

    labelColors = [
        0.0 0.0 0.0
        1.0 0.0 0.0
        0.5 0.5 0.5
    ];

    Lpred = zeros(size(Pred),"uint8");
    Lpred(Pred == "Fire") = 1;
    Lpred(Pred == "Smoke") = 2;

    overlay = labeloverlay( ...
        I,Lpred, ...
        Colormap=[1 0 0; 0.5 0.5 0.5], ...
        Transparency=0.5);

    figure;
    tiledlayout(1,4, ...
        TileSpacing="compact", ...
        Padding="compact");

    nexttile;
    imshow(I);
    title("Image");

    nexttile;
    imshow(label2rgb(GT,labelColors));
    title("Ground Truth");

    nexttile;
    imshow(label2rgb(Pred,labelColors));
    title("Prediction");

    nexttile;
    imshow(overlay);
    title("Predicted Overlay");

    sgtitle(figureTitle);
end


%% ==========================================
%% Best and Worst Test Images
%% ==========================================

[bestFM,bestIdx] = max(resultsDL.FM_Foreground);
[worstFM,worstIdx] = min(resultsDL.FM_Foreground);

fprintf("\n");
fprintf("=====================================\n");
fprintf("BEST TEST IMAGE\n");
fprintf("=====================================\n");
fprintf("Image : %s\n",resultsDL.imageName(bestIdx));
fprintf("Foreground FM = %.4f\n",bestFM);

fprintf("\n");

fprintf("=====================================\n");
fprintf("WORST TEST IMAGE\n");
fprintf("=====================================\n");
fprintf("Image : %s\n",resultsDL.imageName(worstIdx));
fprintf("Foreground FM = %.4f\n",worstFM);
%% VISUALIZATION
function showPredictionCase(imds,GTds,Predds,index,titleText)

    I = readimage(imds,index);
    GT = readimage(GTds,index);
    Pred = readimage(Predds,index);

    labelColors = [
        0.0 0.0 0.0      % Background
        1.0 0.0 0.0      % Fire
        0.5 0.5 0.5      % Smoke
    ];

    Lpred = zeros(size(Pred),"uint8");
    Lpred(Pred == "Fire") = 1;
    Lpred(Pred == "Smoke") = 2;

    overlay = labeloverlay( ...
        I, ...
        Lpred, ...
        Colormap=[1 0 0; 0.5 0.5 0.5], ...
        Transparency=0.45);

    figure;
    tiledlayout(1,4, ...
        TileSpacing="compact", ...
        Padding="compact");

    nexttile;
    imshow(I);
    title("Image");

    nexttile;
    imshow(label2rgb(GT,labelColors));
    title("Ground Truth");

    nexttile;
    imshow(label2rgb(Pred,labelColors));
    title("Prediction");

    nexttile;
    imshow(overlay);
    title("Predicted Overlay");

    sgtitle(titleText);
end

hasForeground = resultsDL.GT_TotalAreaPercent > 0;

validIndices = find(hasForeground);

[bestFM,localBest] = max(resultsDL.FM_Foreground(validIndices));
bestIdx = validIndices(localBest);

[worstFM,localWorst] = min(resultsDL.FM_Foreground(validIndices));
worstIdx = validIndices(localWorst);

showPredictionCase(...
    imdsTest,...
    pxdsTest,...
    pxdsPred,...
    bestIdx,...
    sprintf("BEST CASE (FM = %.3f)",bestFM));

showPredictionCase(...
    imdsTest,...
    pxdsTest,...
    pxdsPred,...
    worstIdx,...
    sprintf("WORST CASE (FM = %.3f)",worstFM));

DeepLabSummary = table( ...
    metricsDL.DataSetMetrics.GlobalAccuracy, ...
    metricsDL.DataSetMetrics.MeanAccuracy, ...
    metricsDL.DataSetMetrics.MeanIoU, ...
    metricsDL.DataSetMetrics.WeightedIoU, ...
    metricsDL.DataSetMetrics.MeanBFScore, ...
    'VariableNames', ...
    ["GlobalAccuracy","MeanAccuracy", ...
     "MeanIoU","WeightedIoU","MeanBFScore"]);

disp(DeepLabSummary);
