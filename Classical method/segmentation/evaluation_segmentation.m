function [TP,FP,FN,CR,CM,FM] = evaluation_segmentation(BW,GT)
% BW: predicted binary mask
% GT: ground-truth binary mask

    BW = logical(BW);
    GT = logical(GT);

    TP = nnz(BW & GT);
    FP = nnz(BW & ~GT);
    FN = nnz(~BW & GT);

    %% Correctness: TP/(TP+FP)
    if TP + FP == 0
        if TP + FN == 0
            CR = 1;   % Both masks are empty
        else
            CR = 0;   % Prediction empty, GT nonempty
        end
    else
        CR = TP/(TP+FP);
    end

    %% Completeness: TP/(TP+FN)
    if TP + FN == 0
        if TP + FP == 0
            CM = 1;   % Both masks are empty
        else
            CM = 0;   % GT empty, prediction nonempty
        end
    else
        CM = TP/(TP+FN);
    end

    %% Lecture F-measure
    if CR + CM == 0
        FM = 0;
    else
        FM = 2*CR*CM/(CR+CM);
    end
end