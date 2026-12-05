function [fireMaskOut,smokeMaskOut,regionTable] = ...
    classifyForegroundRegions(I,foregroundMask)

% Classify connected foreground regions as fire or smoke
% using colour, intensity, and morphological descriptors.

    I = im2double(I);

    R = I(:,:,1);
    G = I(:,:,2);
    B = I(:,:,3);

    HSV = rgb2hsv(I);
    S = HSV(:,:,2);
    V = HSV(:,:,3);

    foregroundMask = logical(foregroundMask);

    CC = bwconncomp(foregroundMask);

    stats = regionprops( ...
        CC, ...
        "Area", ...
        "Perimeter", ...
        "Solidity", ...
        "Eccentricity", ...
        "PixelIdxList");

    fireMaskOut = false(size(foregroundMask));
    smokeMaskOut = false(size(foregroundMask));

    numRegions = CC.NumObjects;

    regionIndex = (1:numRegions)';
    areaValue = zeros(numRegions,1);
    solidityValue = zeros(numRegions,1);
    eccentricityValue = zeros(numRegions,1);
    circularityValue = zeros(numRegions,1);

    meanR = zeros(numRegions,1);
    meanG = zeros(numRegions,1);
    meanB = zeros(numRegions,1);
    meanS = zeros(numRegions,1);
    meanV = zeros(numRegions,1);

    assignedClass = strings(numRegions,1);

    for k = 1:numRegions

        pixels = stats(k).PixelIdxList;

        areaValue(k) = stats(k).Area;
        solidityValue(k) = stats(k).Solidity;
        eccentricityValue(k) = stats(k).Eccentricity;

        perimeterValue = stats(k).Perimeter;

        if perimeterValue > 0
            circularityValue(k) = ...
                4*pi*stats(k).Area/(perimeterValue^2);
        else
            circularityValue(k) = 0;
        end

        meanR(k) = mean(R(pixels));
        meanG(k) = mean(G(pixels));
        meanB(k) = mean(B(pixels));

        meanS(k) = mean(S(pixels));
        meanV(k) = mean(V(pixels));

        %% Handcrafted classification rules

        fireScore = ...
            2*(meanR(k)-meanB(k)) + ...
            meanV(k) + ...
            0.5*meanS(k);

        smokeNeutrality = ...
            abs(meanR(k)-meanG(k)) + ...
            abs(meanG(k)-meanB(k));

        smokeScore = ...
            (1-meanS(k)) + ...
            (1-smokeNeutrality);

        isFire = ...
            meanR(k) > meanG(k) && ...
            meanG(k) >= meanB(k) && ...
            meanV(k) > 0.40 && ...
            fireScore > smokeScore;

        isSmoke = ...
            meanS(k) < 0.45 && ...
            smokeNeutrality < 0.20;

        if isFire
            fireMaskOut(pixels) = true;
            assignedClass(k) = "Fire";

        elseif isSmoke
            smokeMaskOut(pixels) = true;
            assignedClass(k) = "Smoke";

        else
            assignedClass(k) = "Background";
        end
    end

    regionTable = table( ...
        regionIndex, ...
        areaValue, ...
        solidityValue, ...
        eccentricityValue, ...
        circularityValue, ...
        meanR, ...
        meanG, ...
        meanB, ...
        meanS, ...
        meanV, ...
        assignedClass);
end

