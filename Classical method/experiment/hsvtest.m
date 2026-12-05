%% HSV-based smoke segmentation test

close all;
clc;

% Select one test image
idx = 5;

I = readimage(imdsTest,idx);
GT = readimage(pxdsTest,idx);

% Extract ground-truth smoke mask
GT_smoke = GT == "Smoke";

%% Convert RGB image to HSV

I_hsv = rgb2hsv(I);

H = I_hsv(:,:,1);
S = I_hsv(:,:,2);
V = I_hsv(:,:,3);

%% HSV smoke conditions

% Smoke is generally weakly saturated and moderately bright
satThreshold = 0.40;
valueMin = 0.25;
valueMax = 0.90;

smokeMaskHSV = ...
    (S < satThreshold) & ...
    (V > valueMin) & ...
    (V < valueMax);

%% Optional RGB neutrality condition

I_double = im2double(I);

R = I_double(:,:,1);
G = I_double(:,:,2);
B = I_double(:,:,3);

% Smoke pixels usually have similar RGB channel values
rgbDifference = max(cat(3,R,G,B),[],3) - ...
                min(cat(3,R,G,B),[],3);

neutralMask = rgbDifference < 0.18;

smokeMaskHSV = smokeMaskHSV & neutralMask;

%% Remove obvious sky pixels

% Bright blue sky often has B greater than R
blueSkyMask = (B > R + 0.08) & (B > G);

smokeMaskHSV(blueSkyMask) = false;

%% Morphological post-processing

smokeMaskHSV = medfilt2(smokeMaskHSV,[5 5]);
smokeMaskHSV = bwareaopen(smokeMaskHSV,50);
smokeMaskHSV = imclose(smokeMaskHSV,strel("disk",4));
smokeMaskHSV = imfill(smokeMaskHSV,"holes");

%% Evaluation

[TP,FP,FN,CR,CM,FM] = evaluation_segmentation( ...
    smokeMaskHSV,GT_smoke);

fprintf("\nHSV smoke detection\n");
fprintf("Image: %s\n",imdsTest.Files{idx});
fprintf("GT smoke pixels: %d\n",nnz(GT_smoke));
fprintf("Predicted smoke pixels: %d\n",nnz(smokeMaskHSV));
fprintf("TP: %d\n",TP);
fprintf("FP: %d\n",FP);
fprintf("FN: %d\n",FN);
fprintf("Correctness: %.4f\n",CR);
fprintf("Completeness: %.4f\n",CM);
fprintf("F-measure: %.4f\n",FM);

%% Visualisation

figure;
tiledlayout(2,3,"TileSpacing","compact");

nexttile;
imshow(I);
title("Original image");

nexttile;
imshow(S,[]);
title("Saturation");

nexttile;
imshow(V,[]);
title("Value");

nexttile;
imshow(GT_smoke);
title("Ground-truth smoke");

nexttile;
imshow(smokeMaskHSV);
title(sprintf("HSV prediction, FM = %.3f",FM));

nexttile;
imshow(labeloverlay(I,smokeMaskHSV, ...
    "Colormap",[1 0 0], ...
    "Transparency",0.5));
title("Prediction overlay");