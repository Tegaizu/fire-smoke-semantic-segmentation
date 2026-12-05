%% Fire and Smoke Semantic Segmentation
clear;
close all;
clc;

rng(1);   % Reproducibility

%% Dataset paths
datasetRoot = "C:\Users\tegai\Documents\Master plan\courses\2nd year\second semester\Computer vision\project\Project\Fire and Smoke Segmentation.v1-raw-images.coco-segmentation";

trainImageDir = fullfile(datasetRoot,"train");
trainMaskDir  = fullfile(datasetRoot,"train","GT_TRAIN");

valImageDir = fullfile(datasetRoot,"valid");
valMaskDir  = fullfile(datasetRoot,"valid","GT_VALID");

testImageDir = fullfile(datasetRoot,"test");
testMaskDir  = fullfile(datasetRoot,"test","GT_TEST");

%% Semantic classes
classNames = ["Background","Fire","Smoke"];
labelIDs   = [0 1 2];

numClasses = numel(classNames);

%% Image datastores
imdsTrain = imageDatastore(trainImageDir, ...
    FileExtensions=[".jpg",".jpeg",".png"]);

imdsVal = imageDatastore(valImageDir, ...
    FileExtensions=[".jpg",".jpeg",".png"]);

imdsTest = imageDatastore(testImageDir, ...
    FileExtensions=[".jpg",".jpeg",".png"]);

%% Pixel-label datastores
pxdsTrain = pixelLabelDatastore( ...
    trainMaskDir, ...
    classNames, ...
    labelIDs, ...
    FileExtensions=".png");

pxdsVal = pixelLabelDatastore( ...
    valMaskDir, ...
    classNames, ...
    labelIDs, ...
    FileExtensions=".png");

pxdsTest = pixelLabelDatastore( ...
    testMaskDir, ...
    classNames, ...
    labelIDs, ...
    FileExtensions=".png");

%% Verify dataset sizes
fprintf("Training images: %d\n",numel(imdsTrain.Files));
fprintf("Training masks:  %d\n",numel(pxdsTrain.Files));

fprintf("Validation images: %d\n",numel(imdsVal.Files));
fprintf("Validation masks:  %d\n",numel(pxdsVal.Files));

fprintf("Test images: %d\n",numel(imdsTest.Files));
fprintf("Test masks:  %d\n",numel(pxdsTest.Files));

assert(numel(imdsTrain.Files) == numel(pxdsTrain.Files), ...
    "Training image and mask counts do not match.");

assert(numel(imdsVal.Files) == numel(pxdsVal.Files), ...
    "Validation image and mask counts do not match.");

assert(numel(imdsTest.Files) == numel(pxdsTest.Files), ...
    "Test image and mask counts do not match.");

for k = 1:5

    I = readimage(imdsTrain,k);
    GT = readimage(pxdsTrain,k);

    figure;
    subplot(1,2,1)
    imshow(I)
    title(imdsTrain.Files{k},"Interpreter","none")

    subplot(1,2,2)
    imshow(label2rgb(GT))
    title(pxdsTrain.Files{k},"Interpreter","none")
end

checkPairing(imdsTrain.Files,pxdsTrain.Files,"Training"); %CHECK PAIRING
checkPairing(imdsVal.Files,pxdsVal.Files,"Validation");
checkPairing(imdsTest.Files,pxdsTest.Files,"Test");

function checkPairing(imageFiles,maskFiles,splitName)

    imageFiles = string(imageFiles);
    maskFiles  = string(maskFiles);

    imageNames = strings(size(imageFiles));
    maskNames  = strings(size(maskFiles));

    for k = 1:numel(imageFiles)
        [~,imageNames(k),~] = fileparts(imageFiles(k));
        [~,maskNames(k),~]  = fileparts(maskFiles(k));
    end

    mismatch = imageNames ~= maskNames;

    if any(mismatch)
        fprintf("\nMismatched files in %s set:\n",splitName);

        indices = find(mismatch);

        for k = indices'
            fprintf("Image: %s\n",imageNames(k));
            fprintf("Mask:  %s\n\n",maskNames(k));
        end

        error("%s image-mask pairing is incorrect.",splitName);
    else
        fprintf("%s image-mask pairing verified.\n",splitName);
    end
end

%% Visual verification
numSamples = min(6,numel(imdsTrain.Files));
indices = randperm(numel(imdsTrain.Files),numSamples);

% One color for each category:
% Background = black
% Fire       = red
% Smoke      = gray
labelColors = [
    0.0 0.0 0.0
    1.0 0.0 0.0
    0.5 0.5 0.5
];

figure;
tiledlayout(numSamples,3,"TileSpacing","compact");

for k = 1:numSamples

    I = readimage(imdsTrain,indices(k));
    C = readimage(pxdsTrain,indices(k));

    nexttile;
    imshow(I);
    title("Image");

    nexttile;
    GTdisplay = label2rgb(C,labelColors);
    imshow(GTdisplay);
    title("Ground Truth");

    nexttile;
    overlay = labeloverlay(I,C, ...
        Colormap=labelColors, ...
        Transparency=0.55);

    imshow(overlay);
    title("Overlay");
end

%% Class distribution in training set
tbl = countEachLabel(pxdsTrain);

disp(tbl);

totalPixels = sum(tbl.PixelCount);
classFrequency = tbl.PixelCount / totalPixels;

classTable = table( ...
    tbl.Name, ...
    tbl.PixelCount, ...
    100*classFrequency, ...
    VariableNames=["Class","PixelCount","Percentage"]);

disp(classTable);

figure;
bar(categorical(tbl.Name),100*classFrequency);
ylabel("Percentage of pixels (%)");
title("Training-set class distribution");
grid on;

%% Network input size
imageSize = [256 256 3];
numClasses = numel(classNames);

% %% Data augmentation
% augmenter = imageDataAugmenter( ...
%     RandRotation=[-15 15], ...
%     RandXReflection=true, ...
%     RandXTranslation=[-10 10], ...
%     RandYTranslation=[-10 10], ...
%     RandXScale=[0.9 1.1], ...
%     RandYScale=[0.9 1.1]);
% 
% pximdsTrain = pixelLabelImageDatastore( ...
%     imdsTrain, ...
%     pxdsTrain, ...
%     DataAugmentation=augmenter, ...
%     OutputSize=imageSize, ...
%     ColorPreprocessing="gray2rgb");
% 
% pximdsVal = pixelLabelImageDatastore( ...
%     imdsVal, ...
%     pxdsVal, ...
%     OutputSize=imageSize, ...
%     ColorPreprocessing="gray2rgb");

%% Combine image and pixel-label datastores
dsTrain = combine(imdsTrain,pxdsTrain);
dsVal   = combine(imdsVal,pxdsVal);

%% Training augmentation
dsTrainAug = transform(dsTrain,@augmentFireSmokeData);

%% Val non-augmentated
dsValPrepared = transform(dsVal,@prepareFireSmokeData);

%% Class weights
classFrequency = tbl.PixelCount ./ sum(tbl.PixelCount);

classWeights = 1 ./ classFrequency;
classWeights = classWeights ./ mean(classWeights);
classWeights = reshape(classWeights,1,[]);

weightTable = table( ...
    tbl.Name, ...
    classFrequency, ...
    classWeights', ...
    VariableNames=["Class","Frequency","Weight"]);
disp(weightTable);

%% Create DeepLabv3+ network
net = deeplabv3plus( ...
    imageSize, ...
    numClasses, ...
    "resnet50");

%analyzeNetwork(net);

%% Weighted cross-entropy loss
lossFcn = @(Y,T) crossentropy(Y,T, ...
    Weights=classWeights, ...
    WeightsFormat="C", ...
    NormalizationFactor="all-elements");

%% Training options
options = trainingOptions("adam", ...
    InitialLearnRate=1e-4, ...
    MaxEpochs=30, ...
    MiniBatchSize=4, ...
    Shuffle="every-epoch", ...
    ValidationData=dsValPrepared, ...
    ValidationFrequency=20, ...
    ValidationPatience=6, ...
    OutputNetwork="best-validation-loss", ...
    Metrics="accuracy", ...
    Plots="training-progress", ...
    Verbose=true, ...
    ExecutionEnvironment="auto");

%% Train network
[trainedNet,trainingInfo] = trainnet( ...
    dsTrainAug, ...
    net, ...
    lossFcn, ...
    options);

save("DeepLabV3Plus_ResNet50_30epoch_FireSmoke.mat", ...
    "trainedNet", ...
    "trainingInfo", ...
    "classNames", ...
    "classWeights", ...
    "imageSize");
%% HELPER FUNCTION
function dataOut = augmentFireSmokeData(dataIn)

    I = dataIn{1};
    C = dataIn{2};   % Categorical mask

    %% Ensure RGB image
    if ismatrix(I) || size(I,3) == 1
        I = repmat(I,1,1,3);
    end

    %% Convert categorical labels to numeric class IDs
    % 0 = Background
    % 1 = Fire
    % 2 = Smoke
    L = zeros(size(C),"uint8");
    L(C == "Fire")  = 1;
    L(C == "Smoke") = 2;

    %% Create the random geometric transformation
    tform = randomAffine2d( ...
        Rotation=[-15 15], ...
        XReflection=true, ...
        XTranslation=[-10 10], ...
        YTranslation=[-10 10], ...
        Scale=[0.9 1.1]);

    outputView = affineOutputView( ...
        size(I), ...
        tform, ...
        BoundsStyle="centerOutput");

    %% Apply the same transformation to the image
    I = imwarp(I,tform, ...
        OutputView=outputView, ...
        InterpolationMethod="bilinear", ...
        FillValues=0);

    %% Apply the same transformation to the numeric mask
    % Nearest neighbour preserves label IDs.
    % FillValues=0 assigns new border pixels to Background.
    L = imwarp(L,tform, ...
        OutputView=outputView, ...
        InterpolationMethod="nearest", ...
        FillValues=uint8(0));

    %% Resize to network input size
    I = imresize(I,[256 256]);
    L = imresize(L,[256 256],"nearest");

    %% Convert numeric labels back to categorical
    C = categorical( ...
        L, ...
        [0 1 2], ...
        ["Background","Fire","Smoke"]);

    dataOut = {I,C};
end

function dataOut = prepareFireSmokeData(dataIn)

    I = dataIn{1};
    C = dataIn{2};

    if size(I,3) == 1
        I = repmat(I,1,1,3);
    end

    I = imresize(I,[256 256]);
    C = imresize(C,[256 256],"nearest");

    dataOut = {I,C};
end
