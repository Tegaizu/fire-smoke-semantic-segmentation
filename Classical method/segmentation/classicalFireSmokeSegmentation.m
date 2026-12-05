function [L,fireMask,smokeMask,debug] = ...
    classicalFireSmokeSegmentation(I,globalSmokeParameters,useActiveContour)

% Fixed classical segmentation pipeline.
%
% Inputs:
%   I                     RGB image
%   globalSmokeParameters Structure loaded from GlobalSmokeParameters.mat
%   useActiveContour      true or false
%
% Outputs:
%   L          uint8 label image:
%              0 = Background
%              1 = Fire
%              2 = Smoke
%   fireMask   logical fire mask
%   smokeMask  logical smoke mask
%   debug      intermediate results

    if nargin < 3
        useActiveContour = true;
    end

    I = im2double(I);

    if ndims(I) == 2 || size(I,3) == 1
        I = repmat(I,1,1,3);
    end

    %% RGB and HSV channels

    R = I(:,:,1);
    G = I(:,:,2);
    B = I(:,:,3);

    HSV = rgb2hsv(I);
    S = HSV(:,:,2);
    V = HSV(:,:,3);

    %% Fire segmentation

    fireFeature = mat2gray((R-B).*V);

    Tfire = graythresh(fireFeature);

    fireMask = imbinarize(fireFeature,Tfire);

    fireMask = fireMask & ...
        (R > G) & ...
        (G >= B);

    fireMask = bwareaopen( ...
        fireMask, ...
        20);

    fireMask = imfill(fireMask,"holes");

    %% Smoke preprocessing

    grayImage = im2gray(I);

    graySmooth = imgaussfilt( ...
        grayImage, ...
        globalSmokeParameters.GrayGaussianSigma);

    %% Non-fire Otsu threshold

    validOtsuPixels = ...
        ~fireMask & ...
        (S < globalSmokeParameters.MaxSmokeSaturation);

    otsuValues = graySmooth(validOtsuPixels);

    if numel(otsuValues) < 100
        otsuValues = graySmooth(~fireMask);
    end

    if numel(otsuValues) < 100
        otsuValues = graySmooth(:);
    end

    otsuValues = otsuValues(isfinite(otsuValues));

    if isempty(otsuValues)
        error("No valid pixels are available for smoke Otsu thresholding.");
    end

    Totsu = graythresh(otsuValues);

    Tsmoke = Totsu + ...
        globalSmokeParameters.ThresholdOffset;

    Tsmoke = min(max(Tsmoke,0),1);

    %% Dark-class smoke initialization

    smokeInitial = graySmooth < Tsmoke;

    smokeInitial = smokeInitial & ...
        ~fireMask & ...
        (S < globalSmokeParameters.MaxSmokeSaturation);

    smokeInitial = imopen( ...
        smokeInitial, ...
        strel("disk",globalSmokeParameters.OpeningRadius));

    smokeInitial = imclose( ...
        smokeInitial, ...
        strel("disk",globalSmokeParameters.ClosingRadius));

    smokeInitial = imfill(smokeInitial,"holes");

    smokeInitial = bwareaopen( ...
        smokeInitial, ...
        globalSmokeParameters.MinArea);

    %% Optional active contour

    if useActiveContour && ...
            any(smokeInitial,"all") && ...
            isfinite(globalSmokeParameters.SmoothFactor) && ...
            isfinite(globalSmokeParameters.ContractionBias)

        smokeMask = activecontour( ...
            graySmooth, ...
            smokeInitial, ...
            "Chan-Vese", ...
            "SmoothFactor", ...
                globalSmokeParameters.SmoothFactor, ...
            "ContractionBias", ...
                globalSmokeParameters.ContractionBias);

        smokeMask = imfill(smokeMask,"holes");

        smokeMask = bwareaopen( ...
            smokeMask, ...
            globalSmokeParameters.MinArea);

    else
        smokeMask = smokeInitial;
    end

    %% Resolve overlap

    smokeMask(fireMask) = false;

    %% Three-class output

    L = zeros(size(fireMask),"uint8");

    L(fireMask) = 1;
    L(smokeMask) = 2;

    %% Debug outputs

    debug.FireFeature = fireFeature;
    debug.GrayImage = grayImage;
    debug.GraySmooth = graySmooth;

    debug.NonFireOtsuThreshold = Totsu;
    debug.FinalSmokeThreshold = Tsmoke;

    debug.SmokeInitial = smokeInitial;
    debug.FireMask = fireMask;
    debug.SmokeMask = smokeMask;
end