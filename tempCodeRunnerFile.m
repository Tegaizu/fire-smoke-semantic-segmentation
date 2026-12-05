%% DeepLabv3+ vs Classical Segmentation
% Generate a comparison chart from existing results.
% No network training or inference required.

clear;
close all;
clc;

projectRoot = fileparts(fileparts(mfilename('fullpath')));

%% Load experimental results

T = readtable(fullfile(projectRoot, ...
    "comparisonDLvsCLASS", ...
    "SummaryComparisonTable.csv"));

%% Prepare data

classes = string(T.Class);

meanFM = [
    T.ClassicalMeanFM, ...
    T.DeepLabMeanFM
];

%% Generate comparison figure

figure('Color','w', ...
    'Position',[100 100 1000 550]);

b = bar(meanFM,'grouped');

b(1).FaceColor = [0.55 0.60 0.68];
b(2).FaceColor = [0.05 0.58 0.53];

xticks(1:height(T));
xticklabels(classes);

ylabel('Mean F-measure');
xlabel('Segmentation class');

title('DeepLabv3+ vs Classical Segmentation');

legend('Classical Methods','DeepLabv3+', ...
    'Location','northoutside', ...
    'Orientation','horizontal');

ylim([0 1.05]);
grid on;

%% Add numerical labels

for k = 1:numel(b)

    text(b(k).XEndPoints, ...
         b(k).YEndPoints + 0.02, ...
         compose('%.3f',b(k).YData), ...
         'HorizontalAlignment','center', ...
         'FontSize',11);

end

set(gca,'FontSize',12);

%% Export figure

docsDir = fullfile(projectRoot,"docs");

if ~isfolder(docsDir)
    mkdir(docsDir);
end

exportgraphics(gcf, ...
    fullfile(docsDir,"method_comparison.png"), ...
    'Resolution',300);

disp("Comparison figure exported successfully.");
