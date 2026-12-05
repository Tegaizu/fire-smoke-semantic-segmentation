close all;
clc;

Sopt = load("SmokeTrainingOptimizationResults.mat");
results = Sopt.smokeOptimizationResults;

results = results(results.processedSuccessfully,:);
fprintf("Successful training images: %d\n",height(results));

figure;

histogram( ...
    results.bestThresholdOffset, ...
    BinMethod="integers");

xlabel("Best Otsu threshold offset");
ylabel("Number of training images");
title("Per-Image Selection of Otsu Threshold Offset");
grid on;

offsetValues = unique(results.bestThresholdOffset);
offsetCounts = zeros(size(offsetValues));

for k = 1:numel(offsetValues)
    offsetCounts(k) = nnz( ...
        abs(results.bestThresholdOffset-offsetValues(k)) < 1e-9);
end

figure;

bar(offsetValues,offsetCounts);

xlabel("Selected Otsu threshold offset");
ylabel("Number of training images");
title("Training Selection Frequency of Otsu Offset");
grid on;

exportgraphics( ...
    gcf, ...
    "OtsuOffsetSelectionFrequency.png", ...
    Resolution=300);

globalOffset = median(results.bestThresholdOffset);

hold on;
xline(globalOffset,"--", ...
    sprintf("Median = %.3f",globalOffset), ...
    LineWidth=1.5);
hold off;

%%=======Active contour=========%%

acRows = ...
    results.processingMessage == "Otsu + active contour" & ...
    isfinite(results.bestMuSmoke) & ...
    isfinite(results.bestNiSmoke);

resultsAC = results(acRows,:);

fprintf("Images selecting active contour: %d\n",height(resultsAC));

muValues = unique(resultsAC.bestMuSmoke);
muCounts = zeros(size(muValues));

for k = 1:numel(muValues)
    muCounts(k) = nnz(resultsAC.bestMuSmoke == muValues(k));
end

figure;

bar(muValues,muCounts);

xlabel("Selected SmoothFactor");
ylabel("Number of training images");
title("Training Selection Frequency of SmoothFactor");
grid on;

exportgraphics( ...
    gcf, ...
    "SmoothFactorSelectionFrequency.png", ...
    Resolution=300);

niValues = unique(resultsAC.bestNiSmoke);
niCounts = zeros(size(niValues));

for k = 1:numel(niValues)
    niCounts(k) = nnz( ...
        abs(resultsAC.bestNiSmoke-niValues(k)) < 1e-9);
end

figure;

bar(niValues,niCounts);

xlabel("Selected ContractionBias");
ylabel("Number of training images");
title("Training Selection Frequency of ContractionBias");
grid on;

exportgraphics( ...
    gcf, ...
    "ContractionBiasSelectionFrequency.png", ...
    Resolution=300);

globalMu = mode(resultsAC.bestMuSmoke);
globalNi = mode(resultsAC.bestNiSmoke);

hold on;
xline(globalMu,"--",sprintf("Mode = %.1f",globalMu),LineWidth=1.5);
hold off;

figure;

scatter( ...
    results.bestOtsuFM, ...
    results.bestSmokeFM, ...
    45, ...
    "filled");

hold on;
plot([0 1],[0 1],"--","LineWidth",1.5);
hold off;

xlabel("Otsu initialization F-measure");
ylabel("Best final smoke F-measure");
title("Effect of Active-Contour Refinement on Training Images");
xlim([0 1]);
ylim([0 1]);
axis square;
grid on;

exportgraphics( ...
    gcf, ...
    "OtsuVsBestFinalFM.png", ...
    Resolution=300);

methodNames = categorical( ...
    ["Otsu only","Otsu + active contour"]);

methodCounts = [
    nnz(results.processingMessage == "Otsu only")
    nnz(results.processingMessage == "Otsu + active contour")
];

figure;

bar(methodNames,methodCounts);

ylabel("Number of training images");
title("Best Per-Image Classical Method During Training");
grid on;

text( ...
    1:2, ...
    methodCounts + 2, ...
    compose("%d%%",round(100*methodCounts/sum(methodCounts))), ...
    HorizontalAlignment="center", ...
    FontWeight="bold");

exportgraphics( ...
    gcf, ...
    "TrainingMethodSelection.png", ...
    Resolution=300);

methodLabels = ["Otsu only","Otsu + active contour"];
meanValidationSmokeFM = [0.3896 0.3794];

figure;
bar(1:2,meanValidationSmokeFM);

xticks(1:2);
xticklabels(methodLabels);

ylabel("Mean validation smoke F-measure");
title("Validation-Based Final Method Selection");
ylim([0 0.45]);
grid on;

text( ...
    1:2, ...
    meanValidationSmokeFM + 0.01, ...
    compose("%.3f",meanValidationSmokeFM), ...
    HorizontalAlignment="center", ...
    FontWeight="bold");