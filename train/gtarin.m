%% Extract semantic segmentation masks from COCO JSON
clear;
close all;
clc;

%% Paths
datasetFolder = "C:\Users\tegai\Documents\Master plan\courses\2nd year\second semester\Computer vision\project\Project\Fire and Smoke Segmentation.v1-raw-images.coco-segmentation\train";

jsonFile = fullfile(datasetFolder,"_annotations.coco.json");
maskFolder = fullfile(datasetFolder,"GT_TRAIN");

if ~isfolder(maskFolder)
    mkdir(maskFolder);
end

%% Read JSON
jsonText = fileread(jsonFile);
coco = jsondecode(jsonText);

images = coco.images;
annotations = coco.annotations;

fprintf("Number of images: %d\n",numel(images));
fprintf("Number of annotations: %d\n",numel(annotations));

%% Generate one mask for every image
for i = 1:numel(images)

    imageID = images(i).id;
    imageName = string(images(i).file_name);

    imageHeight = images(i).height;
    imageWidth  = images(i).width;

    % 0 = background
    mask = zeros(imageHeight,imageWidth,"uint8");

    % Find every annotation belonging to this image
    annotationIndices = find([annotations.image_id] == imageID);

    for j = annotationIndices

        categoryID = annotations(j).category_id;

        % Actual semantic labels:
        % 1 = fire
        % 2 = smoke
        if categoryID ~= 1 && categoryID ~= 2
            continue;
        end

segmentation = annotations(j).segmentation;

if iscell(segmentation)
    polygons = segmentation;
else
    polygons = {segmentation};
end

for p = 1:numel(polygons)

    coordinates = polygons{p};
    coordinates = coordinates(:)';

    x = coordinates(1:2:end);
    y = coordinates(2:2:end);

    polygonMask = poly2mask( ...
        x,y,imageHeight,imageWidth);

    mask(polygonMask) = uint8(categoryID);
end
    end

    %% Save using the original base filename
    [~,baseName,~] = fileparts(imageName);
    outputName = baseName + ".png";

    imwrite(mask,fullfile(maskFolder,outputName));

    fprintf("Created mask %d/%d: %s\n", ...
        i,numel(images),outputName);
end

disp("Ground-truth extraction completed.");