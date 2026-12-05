%% Classical fire and smoke segmentation
% Otsu + constrained region growing + Chan-Vese active contour
% Diagnostic version for one training image containing both Fire and Smoke.

close all;
clc;

%% 1. Select a representative training image containing both classes
index = selectTrainingImageWithBothClasses(pxdsTrain);

Ioriginal = readimage(imdsTrain,index);
GT = readimage(pxdsTrain,index);

fprintf("Selected training index: %d\n",index);
fprintf("Fire pixels:  %d\n",nnz(GT == "Fire"));
fprintf("Smoke pixels: %d\n",nnz(GT == "Smoke"));

I = im2double(Ioriginal);

%% 2. Parameters

% Fire initialization
params.FireMinArea = 20;

% Smoke Canny initialization
params.CannyLowThreshold  = 0.05;
params.CannyHighThreshold = 0.15;
params.CannySigma = 2.0;

params.EdgeDilateRadius = 2;
params.EdgeClosingRadius = 8;
params.SmokeMinArea = 100;

params.MaxSmokeSaturation = 0.60;

% Active-contour parameter grids
mu = 0:0.5:1;
ni = -1:0.2:1;

labelColors = [
    0.0 0.0 0.0
    1.0 0.0 0.0
    0.5 0.5 0.5
];

%% 3. Compute image channels
R = I(:,:,1);
G = I(:,:,2);
B = I(:,:,3);

HSV = rgb2hsv(I);
S = HSV(:,:,2);
V = HSV(:,:,3);

BW_fire = GT == "Fire";
BW_smoke = GT == "Smoke";

%% 4. Fire initialization with Otsu
[fireFeature,seg_otsu_fire] = initializeFireMask( ...
    R,G,B,V,params.FireMinArea);

%% 5. Smoke initialization using Canny edges
[grayImage,graySmooth,grayEnhanced, ...
    smokeEdges,seg_canny_smoke] = ...
    initializeSmokeWithCanny( ...
        I,S,seg_otsu_fire,params);
figure;
tiledlayout(2,4, ...
    "TileSpacing","compact", ...
    "Padding","compact");

nexttile;
imshow(Ioriginal);
title("Original");

nexttile;
imshow(grayImage);
title("Grayscale");

nexttile;
imshow(graySmooth);
title("Gaussian filtered");

nexttile;
imshow(grayEnhanced);
title("Contrast enhanced");

nexttile;
imshow(smokeEdges);
title(sprintf("Canny edges: %d px",nnz(smokeEdges)));

nexttile;
imshow(seg_canny_smoke);
title(sprintf("Filled Canny mask: %d px", ...
    nnz(seg_canny_smoke)));

nexttile;
imshow(BW_smoke);
title("Smoke GT");

nexttile;
imshowpair(seg_canny_smoke,BW_smoke);
title("Canny initialization vs GT");

% %%6 Multi-seed region growing
% 
% seg_rg_smoke = multiSeedRegionGrowing( ...
%     graySmooth, ...
%     seg_otsu_smoke, ...
%     allowedMask, ...
%     params.RegionGrowingTolerance, ...
%     params.MinSeedArea, ...
%     params.RegionClosingRadius, ...
%     params.SmokeMinArea);

% figure;
% tiledlayout(2,4,"TileSpacing","compact","Padding","compact");
% 
% nexttile;
% imshow(Ioriginal);
% title("Original");
% 
% nexttile;
% imshow(grayImage);
% title("Grayscale");
% 
% nexttile;
% imshow(graySmooth);
% title("Gaussian filtered");
% 
% nexttile;
% imshow(smokeFeature);
% title("Smoke feature");
% 
% nexttile;
% imshow(seg_otsu_smoke);
% title(sprintf("Otsu seeds: %d px",nnz(seg_otsu_smoke)));
% 
% nexttile;
% imshow(allowedMask);
% title(sprintf("Allowed mask: %d px",nnz(allowedMask)));
% 
% nexttile;
% imshow(labeloverlay(Ioriginal,allowedMask));
% title("Allowed region");
% 
% nexttile;
% imshow(labeloverlay(Ioriginal,seg_otsu_smoke));
% title("Otsu seeds");

[~,~,~,CR_canny,CM_canny,FM_canny] = ...
    evaluation_segmentation( ...
        seg_canny_smoke, ...
        BW_smoke);

fprintf("\nCanny smoke initialization:\n");
fprintf("CR = %.4f\n",CR_canny);
fprintf("CM = %.4f\n",CM_canny);
fprintf("FM = %.4f\n",FM_canny);

fprintf("\nCanny smoke diagnostics:\n");
fprintf("Edge pixels:       %d\n",nnz(smokeEdges));
fprintf("Filled-mask pixels:%d\n",nnz(seg_canny_smoke));
fprintf("GT smoke pixels:   %d\n",nnz(BW_smoke));


%% 7. Optimize fire active contour
[seg_ac_fire,bestMuFire,bestNiFire,FM_fire_grid] = ...
    optimizeActiveContour( ...
        fireFeature,seg_otsu_fire,BW_fire, ...
        mu,ni,params.FireMinArea);

fprintf("\nBest fire parameters:\n");
fprintf("SmoothFactor = %.2f\n",bestMuFire);
fprintf("ContractionBias = %.2f\n",bestNiFire);
fprintf("Maximum fire FM = %.4f\n",max(FM_fire_grid(:)));

%% 8. Optimize smoke active contour
[seg_ac_smoke,bestMuSmoke,bestNiSmoke,FM_smoke_grid] = ...
    optimizeActiveContour( ...
        grayEnhanced, ...
        seg_canny_smoke, ...
        BW_smoke, ...
        mu, ...
        ni, ...
        params.SmokeMinArea);

fprintf("\nBest smoke parameters:\n");
fprintf("SmoothFactor = %.2f\n",bestMuSmoke);
fprintf("ContractionBias = %.2f\n",bestNiSmoke);
fprintf("Maximum smoke FM = %.4f\n",max(FM_smoke_grid(:)));

%% 9. Resolve class overlap
seg_ac_smoke(seg_ac_fire) = false;

L = zeros(size(seg_ac_fire),"uint8");
L(seg_ac_fire) = 1;
L(seg_ac_smoke) = 2;

%% 10. Final evaluation
[~,~,~,CR_fire,CM_fire,FM_fire] = ...
    evaluation_segmentation(seg_ac_fire,BW_fire);

[~,~,~,CR_smoke,CM_smoke,FM_smoke] = ...
    evaluation_segmentation(seg_ac_smoke,BW_smoke);

BW_foreground = BW_fire | BW_smoke;
seg_foreground = seg_ac_fire | seg_ac_smoke;

[~,~,~,CR_foreground,CM_foreground,FM_foreground] = ...
    evaluation_segmentation(seg_foreground,BW_foreground);

fprintf("\nFinal classical segmentation:\n");
fprintf("Fire:       CR = %.4f, CM = %.4f, FM = %.4f\n", ...
    CR_fire,CM_fire,FM_fire);
fprintf("Smoke:      CR = %.4f, CM = %.4f, FM = %.4f\n", ...
    CR_smoke,CM_smoke,FM_smoke);
fprintf("Foreground: CR = %.4f, CM = %.4f, FM = %.4f\n", ...
    CR_foreground,CM_foreground,FM_foreground);


%% 12. Visualizations
%% 12. Visualizations

figure;
tiledlayout(2,4, ...
    "TileSpacing","compact", ...
    "Padding","compact");

nexttile;
imshow(Ioriginal);
title("Original");

nexttile;
imshow(grayImage);
title("Grayscale");

nexttile;
imshow(graySmooth);
title("Gaussian filtered");

nexttile;
imshow(grayEnhanced);
title("Contrast enhanced");

nexttile;
imshow(smokeEdges);
title("Canny smoke edges");

nexttile;
imshow(seg_canny_smoke);
title(sprintf("Filled Canny mask, FM = %.3f",FM_canny));

nexttile;
imshow(BW_smoke);
title("Smoke GT");

nexttile;
imshowpair(seg_canny_smoke,BW_smoke);
title("Canny initialization vs GT");


figure;
imagesc(ni,mu,FM_fire_grid);
axis xy;
colorbar;
xlabel("Contraction Bias");
ylabel("Smooth Factor");
title("Fire Active Contour F-measure");

figure;
imagesc(ni,mu,FM_smoke_grid);
axis xy;
colorbar;
xlabel("Contraction Bias");
ylabel("Smooth Factor");
title("Smoke Active Contour F-measure");

figure;
tiledlayout(2,4, ...
    "TileSpacing","compact", ...
    "Padding","compact");

nexttile;
imshow(Ioriginal);
title("Original");

nexttile;
imshow(fireFeature);
title("Fire feature");

nexttile;
imshow(seg_otsu_fire);
title("Fire Otsu initialization");

nexttile;
imshow(seg_ac_fire);
title(sprintf("Fire active contour, FM = %.3f",FM_fire));

nexttile;
imshow(label2rgb(GT,labelColors));
title("Ground truth");

nexttile;
imshow(smokeEdges);
title("Canny smoke edges");

nexttile;
imshow(seg_ac_smoke);
title(sprintf("Smoke active contour, FM = %.3f",FM_smoke));

nexttile;
imshow(label2rgb(L,labelColors));
title(sprintf("Final segmentation, FG FM = %.3f", ...
    FM_foreground));

%% ======================= Local functions ===============================

function index = selectTrainingImageWithBothClasses(pxdsTrain)

    numTrain = numel(pxdsTrain.Files);
    candidateIndices = zeros(numTrain,1);
    foregroundCounts = zeros(numTrain,1);
    count = 0;

    for idx = 1:numTrain
        GTtemp = readimage(pxdsTrain,idx);

        firePixels = nnz(GTtemp == "Fire");
        smokePixels = nnz(GTtemp == "Smoke");

        if firePixels > 0 && smokePixels > 0
            count = count + 1;
            candidateIndices(count) = idx;
            foregroundCounts(count) = firePixels + smokePixels;
        end
    end

    candidateIndices = candidateIndices(1:count);
    foregroundCounts = foregroundCounts(1:count);

    if isempty(candidateIndices)
        error("No training image contains both fire and smoke.");
    end

    [~,positionLargest] = max(foregroundCounts);
    index = candidateIndices(positionLargest);
end

function [fireFeature,fireMask] = initializeFireMask(R,G,B,V,minArea)

    fireFeature = mat2gray((R-B).*V);

    Tfire = graythresh(fireFeature);
    fireMask = imbinarize(fireFeature,Tfire);

    fireMask = fireMask & (R > G) & (G >= B);
    fireMask = bwareaopen(fireMask,minArea);
    fireMask = imfill(fireMask,"holes");
end


function [grayImage,graySmooth,grayEnhanced, ...
    smokeEdges,smokeMask] = ...
    initializeSmokeWithCanny(I,S,fireMask,params)

    %% Grayscale preprocessing
    grayImage = im2gray(I);

    graySmooth = imgaussfilt( ...
        grayImage, ...
        params.CannySigma);

    grayEnhanced = adapthisteq( ...
        graySmooth, ...
        NumTiles=[8 8], ...
        ClipLimit=0.01);

    %% Canny edge detection
    smokeEdges = edge( ...
        grayEnhanced, ...
        "Canny", ...
        [params.CannyLowThreshold ...
         params.CannyHighThreshold], ...
        params.CannySigma);

    %% Exclude internal fire region
    % Do not remove every edge touching fire yet, because smoke and fire
    % share a physical boundary.
   fireInterior = imerode( ...
    fireMask, ...
    strel("disk",2));

smokeEdges(fireInterior) = false;

    %% Strengthen and connect broken contours
    smokeEdges = imdilate( ...
        smokeEdges, ...
        strel("disk",params.EdgeDilateRadius));

    smokeEdges = imclose( ...
        smokeEdges, ...
        strel("disk",params.EdgeClosingRadius));

    %% Fill enclosed boundaries
    smokeMask = imfill(smokeEdges,"holes");

    %% Smoke constraints
    smokeMask = smokeMask & ...
        (S < params.MaxSmokeSaturation) & ...
        ~fireMask;

    %% Morphological cleanup
    smokeMask = imclose( ...
        smokeMask, ...
        strel("disk",params.EdgeClosingRadius));

    smokeMask = imfill(smokeMask,"holes");

    smokeMask = bwareaopen( ...
        smokeMask, ...
        params.SmokeMinArea);
end

function [bestMask,bestMu,bestNi,FMgrid] = ...
    optimizeActiveContour( ...
        featureImage,initialMask,groundTruth,mu,ni,minArea)

    if ~any(initialMask,"all")
        error("The active-contour initial mask is empty.");
    end

    FMgrid = zeros(numel(mu),numel(ni));

    for k = 1:numel(mu)
        for j = 1:numel(ni)

            candidateMask = activecontour( ...
                featureImage, ...
                initialMask, ...
                "Chan-Vese", ...
                "SmoothFactor",mu(k), ...
                "ContractionBias",ni(j));

            candidateMask = imfill(candidateMask,"holes");
            candidateMask = bwareaopen(candidateMask,minArea);

            [~,~,~,~,~,FMgrid(k,j)] = ...
                evaluation_segmentation( ...
                    candidateMask,groundTruth);
        end
    end

    [~,linearIndex] = max(FMgrid(:));
    [bestMuIndex,bestNiIndex] = ...
        ind2sub(size(FMgrid),linearIndex);

    bestMu = mu(bestMuIndex);
    bestNi = ni(bestNiIndex);

    bestMask = activecontour( ...
        featureImage, ...
        initialMask, ...
        "Chan-Vese", ...
        "SmoothFactor",bestMu, ...
        "ContractionBias",bestNi);

    bestMask = imfill(bestMask,"holes");
    bestMask = bwareaopen(bestMask,minArea);
end
