%% Quick active-contour test on selected test images

close all;
clc;

load("GlobalSmokeParameters.mat","globalSmokeParameters");

testIndices = [19 7];   % best and worst Otsu smoke cases

for k = 1:numel(testIndices)

    idx = testIndices(k);

    I = readimage(imdsTest,idx);
    GT = readimage(pxdsTest,idx);

    BW_smoke = GT == "Smoke";

    %% Otsu-only result

    [L_otsu,fireOtsu,smokeOtsu,debugOtsu] = ...
        classicalFireSmokeSegmentation( ...
            I, ...
            globalSmokeParameters, ...
            false);

    [~,~,~,~,~,FM_otsu] = ...
        evaluation_segmentation( ...
            smokeOtsu, ...
            BW_smoke);

    %% Otsu + active-contour result

    [L_ac,fireAC,smokeAC,debugAC] = ...
        classicalFireSmokeSegmentation( ...
            I, ...
            globalSmokeParameters, ...
            true);

    [~,~,~,~,~,FM_ac] = ...
        evaluation_segmentation( ...
            smokeAC, ...
            BW_smoke);

    fprintf("\nTest index %d\n",idx);
    fprintf("Otsu-only smoke FM:      %.4f\n",FM_otsu);
    fprintf("Otsu + active contour:   %.4f\n",FM_ac);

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
    imshow(debugOtsu.GraySmooth);
    title("Gaussian grayscale");

    nexttile;
    imshow(debugOtsu.SmokeInitial);
    title("Otsu initialization");

    nexttile;
    imshow(BW_smoke);
    title("Smoke GT");

    nexttile;
    imshow(smokeOtsu);
    title(sprintf("Otsu only, FM = %.3f",FM_otsu));

    nexttile;
    imshow(smokeAC);
    title(sprintf("Otsu + AC, FM = %.3f",FM_ac));

    nexttile;
    imshow(label2rgb(L_otsu,labelColors));
    title("Final Otsu result");

    nexttile;
    imshow(label2rgb(L_ac,labelColors));
    title("Final AC result");

    sgtitle(sprintf("Test image %d",idx));
end