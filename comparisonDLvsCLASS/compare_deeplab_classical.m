%% Compare DeepLabv3+ and classical segmentation on test set

close all;
clc;

load("ClassicalTestResults.mat","classicalTestResults");

% Load the file containing resultsDL if it is not already in workspace.
% Example:
load("DeepLab_Test_PerImage_Results.mat","resultsDL");

%% Match rows by image name

deepLabNames = string(resultsDL.imageName);
classicalNames = string(classicalTestResults.imageName);

[commonNames,idxDL,idxClassical] = intersect( ...
    deepLabNames, ...
    classicalNames, ...
    "stable");

if isempty(commonNames)
    error("No matching image names were found between the two result tables.");
end

fprintf("Matched test images: %d\n",numel(commonNames));

if numel(commonNames) ~= height(resultsDL) || ...
        numel(commonNames) ~= height(classicalTestResults)

    warning("Some test images were not matched between the two result tables.");
end

comparisonResults = table( ...
    commonNames, ...
    classicalTestResults.hasFire(idxClassical), ...
    classicalTestResults.hasSmoke(idxClassical), ...
    classicalTestResults.hasForeground(idxClassical), ...
    resultsDL.FM_Fire(idxDL), ...
    classicalTestResults.fireFM(idxClassical), ...
    resultsDL.FM_Smoke(idxDL), ...
    classicalTestResults.smokeFM(idxClassical), ...
    resultsDL.FM_Foreground(idxDL), ...
    classicalTestResults.foregroundFM(idxClassical), ...
    VariableNames=[ ...
        "imageName", ...
        "hasFire", ...
        "hasSmoke", ...
        "hasForeground", ...
        "DeepLab_FireFM", ...
        "Classical_FireFM", ...
        "DeepLab_SmokeFM", ...
        "Classical_SmokeFM", ...
        "DeepLab_ForegroundFM", ...
        "Classical_ForegroundFM"]);

comparisonResults.FireDifference = ...
    comparisonResults.DeepLab_FireFM - ...
    comparisonResults.Classical_FireFM;

comparisonResults.SmokeDifference = ...
    comparisonResults.DeepLab_SmokeFM - ...
    comparisonResults.Classical_SmokeFM;

comparisonResults.ForegroundDifference = ...
    comparisonResults.DeepLab_ForegroundFM - ...
    comparisonResults.Classical_ForegroundFM;

disp(comparisonResults);

save( ...
    "DeepLabVsClassicalResults.mat", ...
    "comparisonResults");

writetable( ...
    comparisonResults, ...
    "DeepLabVsClassicalResults.csv");

%% Select only images containing each evaluated class

fireRows = comparisonResults.hasFire;
smokeRows = comparisonResults.hasSmoke;
foregroundRows = comparisonResults.hasForeground;

fprintf("\nImages used for each comparison:\n");
fprintf("Fire-containing images: %d\n",nnz(fireRows));
fprintf("Smoke-containing images: %d\n",nnz(smokeRows));
fprintf("Foreground-containing images: %d\n",nnz(foregroundRows));

%% Summary statistics

fprintf("\n========================================\n");
fprintf("DEEPLABv3+ VS CLASSICAL TEST COMPARISON\n");

%% Fire statistics — only fire-containing images

fprintf("\nFIRE F-MEASURE\n");
fprintf("Images evaluated: %d\n",nnz(fireRows));

fprintf("DeepLab mean:       %.4f\n", ...
    mean(comparisonResults.DeepLab_FireFM(fireRows)));

fprintf("Classical mean:     %.4f\n", ...
    mean(comparisonResults.Classical_FireFM(fireRows)));

fprintf("DeepLab median:     %.4f\n", ...
    median(comparisonResults.DeepLab_FireFM(fireRows)));

fprintf("Classical median:   %.4f\n", ...
    median(comparisonResults.Classical_FireFM(fireRows)));

%% Smoke statistics — only smoke-containing images

fprintf("\nSMOKE F-MEASURE\n");
fprintf("Images evaluated: %d\n",nnz(smokeRows));

fprintf("DeepLab mean:       %.4f\n", ...
    mean(comparisonResults.DeepLab_SmokeFM(smokeRows)));

fprintf("Classical mean:     %.4f\n", ...
    mean(comparisonResults.Classical_SmokeFM(smokeRows)));

fprintf("DeepLab median:     %.4f\n", ...
    median(comparisonResults.DeepLab_SmokeFM(smokeRows)));

fprintf("Classical median:   %.4f\n", ...
    median(comparisonResults.Classical_SmokeFM(smokeRows)));

%% Foreground statistics

fprintf("\nFOREGROUND F-MEASURE\n");
fprintf("Images evaluated: %d\n",nnz(foregroundRows));

fprintf("DeepLab mean:       %.4f\n", ...
    mean(comparisonResults.DeepLab_ForegroundFM(foregroundRows)));

fprintf("Classical mean:     %.4f\n", ...
    mean(comparisonResults.Classical_ForegroundFM(foregroundRows)));

fprintf("DeepLab median:     %.4f\n", ...
    median(comparisonResults.DeepLab_ForegroundFM(foregroundRows)));

fprintf("Classical median:   %.4f\n", ...
    median(comparisonResults.Classical_ForegroundFM(foregroundRows)));

%% Per-image wins

tolerance = 1e-6;

fireDifference = ...
    comparisonResults.FireDifference(fireRows);

smokeDifference = ...
    comparisonResults.SmokeDifference(smokeRows);

foregroundDifference = ...
    comparisonResults.ForegroundDifference(foregroundRows);

fprintf("\nPER-IMAGE WINS\n");

fprintf("\nFire:\n");
fprintf("DeepLab wins:   %d of %d\n", ...
    nnz(fireDifference > tolerance),numel(fireDifference));

fprintf("Classical wins: %d of %d\n", ...
    nnz(fireDifference < -tolerance),numel(fireDifference));

fprintf("Ties:           %d of %d\n", ...
    nnz(abs(fireDifference) <= tolerance),numel(fireDifference));

fprintf("\nSmoke:\n");
fprintf("DeepLab wins:   %d of %d\n", ...
    nnz(smokeDifference > tolerance),numel(smokeDifference));

fprintf("Classical wins: %d of %d\n", ...
    nnz(smokeDifference < -tolerance),numel(smokeDifference));

fprintf("Ties:           %d of %d\n", ...
    nnz(abs(smokeDifference) <= tolerance),numel(smokeDifference));

fprintf("\nForeground:\n");
fprintf("DeepLab wins:   %d of %d\n", ...
    nnz(foregroundDifference > tolerance), ...
    numel(foregroundDifference));

fprintf("Classical wins: %d of %d\n", ...
    nnz(foregroundDifference < -tolerance), ...
    numel(foregroundDifference));

fprintf("Ties:           %d of %d\n", ...
    nnz(abs(foregroundDifference) <= tolerance), ...
    numel(foregroundDifference));

%% Fire boxplot

numFireImages = nnz(fireRows);

fireData = [
    comparisonResults.DeepLab_FireFM(fireRows)
    comparisonResults.Classical_FireFM(fireRows)
];

fireGroups = [
    repmat("DeepLabv3+",numFireImages,1)
    repmat("Classical",numFireImages,1)
];

figure;
boxchart(categorical(fireGroups),fireData);
ylabel("Fire F-measure");
title("Fire segmentation: DeepLabv3+ vs classical");
ylim([0 1]);
grid on;

%% Smoke boxplot

numSmokeImages = nnz(smokeRows);

smokeData = [
    comparisonResults.DeepLab_SmokeFM(smokeRows)
    comparisonResults.Classical_SmokeFM(smokeRows)
];

smokeGroups = [
    repmat("DeepLabv3+",numSmokeImages,1)
    repmat("Classical",numSmokeImages,1)
];

figure;
boxchart(categorical(smokeGroups),smokeData);
ylabel("Smoke F-measure");
title("Smoke segmentation: DeepLabv3+ vs classical");
ylim([0 1]);
grid on;

%% Foreground boxplot

numForegroundImages = nnz(foregroundRows);

foregroundData = [
    comparisonResults.DeepLab_ForegroundFM(foregroundRows)
    comparisonResults.Classical_ForegroundFM(foregroundRows)
];

foregroundGroups = [
    repmat("DeepLabv3+",numForegroundImages,1)
    repmat("Classical",numForegroundImages,1)
];

figure;
boxchart( ...
    categorical(foregroundGroups), ...
    foregroundData);

ylabel("Foreground F-measure");
title("Foreground segmentation: DeepLabv3+ vs classical");
ylim([0 1]);
grid on;

%% Per-image smoke comparison

smokeComparison = comparisonResults(smokeRows,:);

figure;

plot( ...
    1:height(smokeComparison), ...
    smokeComparison.DeepLab_SmokeFM, ...
    "-o", ...
    "LineWidth",1.5);

hold on;

plot( ...
    1:height(smokeComparison), ...
    smokeComparison.Classical_SmokeFM, ...
    "-s", ...
    "LineWidth",1.5);

hold off;

xlabel("Smoke-containing test image");
ylabel("Smoke F-measure");
title("Per-image smoke segmentation performance");

legend( ...
    "DeepLabv3+", ...
    "Classical", ...
    "Location","best");

xticks(1:height(smokeComparison));
ylim([0 1]);
grid on;

%% Largest smoke-performance differences

smokeComparisonSorted = sortrows( ...
    smokeComparison, ...
    "SmokeDifference", ...
    "descend");

fprintf("\nImages where DeepLab most outperformed classical:\n");

disp(smokeComparisonSorted( ...
    1:min(5,height(smokeComparisonSorted)), ...
    ["imageName", ...
     "DeepLab_SmokeFM", ...
     "Classical_SmokeFM", ...
     "SmokeDifference"]));

fprintf("\nImages with the smallest DeepLab advantage:\n");

firstRow = max(1,height(smokeComparisonSorted)-4);

disp(smokeComparisonSorted( ...
    firstRow:height(smokeComparisonSorted), ...
    ["imageName", ...
     "DeepLab_SmokeFM", ...
     "Classical_SmokeFM", ...
     "SmokeDifference"]));

%% Final summary table for report and presentation

deepLabMean = [
    mean(comparisonResults.DeepLab_FireFM(fireRows));
    mean(comparisonResults.DeepLab_SmokeFM(smokeRows));
    mean(comparisonResults.DeepLab_ForegroundFM(foregroundRows))
];

classicalMean = [
    mean(comparisonResults.Classical_FireFM(fireRows));
    mean(comparisonResults.Classical_SmokeFM(smokeRows));
    mean(comparisonResults.Classical_ForegroundFM(foregroundRows))
];

deepLabMedian = [
    median(comparisonResults.DeepLab_FireFM(fireRows));
    median(comparisonResults.DeepLab_SmokeFM(smokeRows));
    median(comparisonResults.DeepLab_ForegroundFM(foregroundRows))
];

classicalMedian = [
    median(comparisonResults.Classical_FireFM(fireRows));
    median(comparisonResults.Classical_SmokeFM(smokeRows));
    median(comparisonResults.Classical_ForegroundFM(foregroundRows))
];

deepLabImprovement = deepLabMean - classicalMean;

numImagesEvaluated = [
    nnz(fireRows);
    nnz(smokeRows);
    nnz(foregroundRows)
];

summaryComparisonTable = table( ...
    ["Fire";"Smoke";"Foreground"], ...
    numImagesEvaluated, ...
    classicalMean, ...
    deepLabMean, ...
    classicalMedian, ...
    deepLabMedian, ...
    deepLabImprovement, ...
    VariableNames=[ ...
        "Class", ...
        "ImagesEvaluated", ...
        "ClassicalMeanFM", ...
        "DeepLabMeanFM", ...
        "ClassicalMedianFM", ...
        "DeepLabMedianFM", ...
        "DeepLabMeanImprovement"]);

disp(" ");
disp("FINAL SUMMARY COMPARISON TABLE");
disp(summaryComparisonTable);

save( ...
    "SummaryComparisonTable.mat", ...
    "summaryComparisonTable");

writetable( ...
    summaryComparisonTable, ...
    "SummaryComparisonTable.csv");

%% Presentation-ready summary figure

figure( ...
    "Name","Final Method Comparison", ...
    "Position",[100 100 1000 300]);

uitable( ...
    "Data",summaryComparisonTable{:,:}, ...
    "ColumnName",summaryComparisonTable.Properties.VariableNames, ...
    "RowName",[], ...
    "Units","normalized", ...
    "Position",[0 0 1 1]);

sgtitle("DeepLabv3+ versus Classical Segmentation");