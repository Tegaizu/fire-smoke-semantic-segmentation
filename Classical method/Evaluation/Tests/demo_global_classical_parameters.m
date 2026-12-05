close all;
clc;

load("GlobalSmokeParameters.mat","globalSmokeParameters");

index = 102;

I = readimage(imdsTrain,index);
GT = readimage(pxdsTrain,index);

[L_otsu,fireOtsu,smokeOtsu,debugOtsu] = ...
    classicalFireSmokeSegmentation( ...
        I,globalSmokeParameters,false);

[L_ac,fireAC,smokeAC,debugAC] = ...
    classicalFireSmokeSegmentation( ...
        I,globalSmokeParameters,true);

BW_fire = GT == "Fire";
BW_smoke = GT == "Smoke";

[~,~,~,~,~,FM_fire] = ...
    evaluation_segmentation(fireAC,BW_fire);

[~,~,~,~,~,FM_smoke_otsu] = ...
    evaluation_segmentation(smokeOtsu,BW_smoke);

[~,~,~,~,~,FM_smoke_ac] = ...
    evaluation_segmentation(smokeAC,BW_smoke);

fprintf("Fire FM:             %.4f\n",FM_fire);
fprintf("Smoke Otsu FM:       %.4f\n",FM_smoke_otsu);
fprintf("Smoke Otsu + AC FM:  %.4f\n",FM_smoke_ac);

labelColors = [
    0 0 0
    1 0 0
    0.5 0.5 0.5
];

figure;
tiledlayout(2,4,"TileSpacing","compact","Padding","compact");

nexttile;
imshow(I);
title("Original");

nexttile;
imshow(label2rgb(GT,labelColors));
title("Ground truth");

nexttile;
imshow(debugOtsu.SmokeInitial);
title(sprintf("Global Otsu, FM = %.3f",FM_smoke_otsu));

nexttile;
imshow(smokeAC);
title(sprintf("Global Otsu + AC, FM = %.3f",FM_smoke_ac));

nexttile;
imshow(fireAC);
title(sprintf("Fire, FM = %.3f",FM_fire));

nexttile;
imshow(label2rgb(L_otsu,labelColors));
title("Final: Otsu only");

nexttile;
imshow(label2rgb(L_ac,labelColors));
title("Final: Otsu + AC");

nexttile;
imshowpair(smokeAC,BW_smoke);
title("AC smoke vs GT");