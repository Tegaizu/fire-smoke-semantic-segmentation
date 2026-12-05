%% Fire and smoke project setup

clear;
clc;

projectRoot = fileparts(mfilename("fullpath"));

cd(projectRoot);
addpath(genpath(projectRoot));

fprintf("Project root:\n%s\n",projectRoot);
fprintf("All project subfolders added to MATLAB path.\n");

% load(fullfile( ...
%     projectRoot, ...
%     "Classical method", ...
%     "optimization", ...
%     "GlobalSmokeParameters.mat"), ...
%     "globalSmokeParameters");