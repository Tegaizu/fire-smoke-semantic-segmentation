close all;
clc;

%% Test dataset

datasetRoot = "C:\Users\tegai\Documents\Master plan\courses\2nd year\second semester\Computer vision\project\Project\Fire and Smoke Segmentation.v1-raw-images.coco-segmentation\test";

testImageDir = datasetRoot;
testMaskDir = fullfile(datasetRoot,"GT_TEST");

classNames = ["Background","Fire","Smoke"];
labelIDs = [0 1 2];

imdsTest = imageDatastore( ...
    testImageDir, ...
    FileExtensions=[".jpg",".jpeg"]);

pxdsTest = pixelLabelDatastore( ...
    testMaskDir, ...
    classNames, ...
    labelIDs, ...
    FileExtensions=".png");

load("GlobalSmokeParameters.mat","globalSmokeParameters");



testIndices = [19 7];

for n = 1:numel(testIndices)

    index = testIndices(n);

    I = readimage(imdsTest,index);
    GT = readimage(pxdsTest,index);

    [~,fireInitial,smokeInitial] = ...
        classicalFireSmokeSegmentation( ...
            I,globalSmokeParameters,false);

    foregroundInitial = fireInitial | smokeInitial;

    [fireRegion,smokeRegion,regionTable] = ...
        classifyForegroundRegions(I,foregroundInitial);

    BW_fire = GT == "Fire";
    BW_smoke = GT == "Smoke";

    [~,~,~,~,~,FM_fire] = ...
        evaluation_segmentation(fireRegion,BW_fire);

    [~,~,~,~,~,FM_smoke] = ...
        evaluation_segmentation(smokeRegion,BW_smoke);

    fprintf("\nImage %d\n",index);
    fprintf("Descriptor fire FM:  %.4f\n",FM_fire);
    fprintf("Descriptor smoke FM: %.4f\n",FM_smoke);

    disp(regionTable);

    L = zeros(size(fireRegion),"uint8");
L(fireRegion) = 1;
L(smokeRegion) = 2;

labelColors = [
    0 0 0
    1 0 0
    0.5 0.5 0.5
];

figure;

tiledlayout(2,3,"TileSpacing","compact");

nexttile;
imshow(I);
title(sprintf("Original (Image %d)",index));

nexttile;
imshow(foregroundInitial);
title("Initial foreground");

nexttile;
imshow(label2rgb(GT,labelColors));
title("Ground truth");

nexttile;
imshow(fireRegion);
title(sprintf("Fire FM = %.3f",FM_fire));

nexttile;
imshow(smokeRegion);
title(sprintf("Smoke FM = %.3f",FM_smoke));

nexttile;
imshow(label2rgb(L,labelColors));
title("Region descriptor result");

end
%%==
% figure;
% tiledlayout(2,3,"TileSpacing","compact");
% 
% nexttile;
% imshow(I);
% title("Original");
% 
% nexttile;
% imshow(foregroundInitial);
% title("Initial foreground");
% 
% nexttile;
% imshow(label2rgb(GT,labelColors));
% title("Ground truth");
% 
% nexttile;
% imshow(fireRegion);
% title(sprintf("Fire, FM = %.3f",FM_fire));
% 
% nexttile;
% imshow(smokeRegion);
% title(sprintf("Smoke, FM = %.3f",FM_smoke));
% 
% nexttile;
% imshow(label2rgb(L,labelColors));
% title("Region descriptor classification");