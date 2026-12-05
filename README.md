# Fire and Smoke Semantic Segmentation

A comparative computer vision project investigating classical image processing and deep learning techniques for pixel-level fire and smoke segmentation.

## Project Overview

This project explores different approaches to identifying fire and smoke regions in RGB images, comparing conventional image processing algorithms with a DeepLabv3+ semantic segmentation network.

The objective is to evaluate the strengths and limitations of each approach through quantitative performance metrics and qualitative segmentation analysis.

## Semantic Classes

- Background
- Fire
- Smoke

## Technologies

- MATLAB
- Computer Vision Toolbox
- Image Processing Toolbox
- Deep Learning Toolbox
- DeepLabv3+
- ResNet50
- Transfer Learning
- Semantic Segmentation
- COCO Annotations
- Classical Image Processing

## Dataset

The project uses the Fire and Smoke Segmentation dataset available through Roboflow Universe.

- 201 annotated images
- COCO segmentation annotations
- Training, validation and test subsets
- Pixel-level ground-truth masks

The original images and annotations are not included in this repository.

## Methodology

### 1. Dataset Preparation

- Processing of COCO segmentation annotations
- Generation of pixel-level ground-truth masks
- RGB image preparation
- Image and mask resizing to 256 × 256
- Geometric data augmentation
- Categorical pixel-label encoding

### 2. Classical Computer Vision

The classical segmentation pipeline investigates conventional image processing techniques for identifying fire and smoke regions.

The implementation includes segmentation experiments, parameter optimization, region-based analysis and dataset-level evaluation.

### 3. Deep Learning

A DeepLabv3+ semantic segmentation network with a ResNet50 backbone was used for multiclass pixel-level classification.

The pipeline includes network training, data preparation, inference, segmentation-mask generation and performance evaluation.

### 4. Comparative Evaluation

Both approaches were evaluated using common test images and ground-truth annotations.

The evaluation includes:

- Pixel-level accuracy
- Intersection over Union (IoU)
- F-measure
- Precision and recall
- Confusion matrix analysis
- Foreground area estimation
- Best and worst prediction analysis
- Per-image performance comparison

Images were matched by filename to ensure consistency between the classical and deep learning results.

## Experimental Results

### Mean F-measure

| Class | Images Evaluated | Classical Methods | DeepLabv3+ | Absolute Improvement |
|---|---:|---:|---:|---:|
| Fire | 19 | 0.7880 | 0.8832 | +0.0952 |
| Smoke | 14 | 0.4006 | 0.8298 | +0.4292 |
| Foreground | 19 | 0.5278 | 0.9181 | +0.3903 |

### Median F-measure

| Class | Classical Methods | DeepLabv3+ |
|---|---:|---:|
| Fire | 0.8806 | 0.9121 |
| Smoke | 0.3609 | 0.8561 |
| Foreground | 0.5677 | 0.9323 |

The class-specific comparisons include only images containing the corresponding ground-truth class.

### Performance Comparison

![Method Comparison](docs/method_comparison.png)

## Key Findings

- DeepLabv3+ outperformed classical segmentation across all evaluated categories.
- Smoke segmentation exhibited the largest performance improvement.
- Combined foreground segmentation achieved a mean F-measure of 0.9181.
- Classical image processing remained comparatively competitive for fire segmentation.
- The results demonstrate the advantages of learned feature representations for challenging segmentation tasks.

## Repository Structure

- Classical method/ — Classical segmentation, optimization and evaluation
- DeepLabv3+/ — Network training and semantic segmentation evaluation
- comparisonDLvsCLASS/ — Comparative analysis and performance results
- regiondesciptorclass/ — Region descriptor classification experiments
- train/ — Training mask generation script
- valid/ — Validation mask generation script
- test/ — Test mask generation script
- docs/ — Performance visualizations
- setup_project.m — MATLAB project configuration

## Getting Started

### Requirements

- MATLAB
- Image Processing Toolbox
- Computer Vision Toolbox
- Deep Learning Toolbox
- Statistics and Machine Learning Toolbox for applicable classification experiments
- ResNet50 pretrained model support where required

### Project Setup

1. Clone the repository.
2. Open the repository root in MATLAB.
3. Obtain the original dataset and prepare the training, validation and test directories.
4. Execute setup_project.m.
5. Generate ground-truth masks using the corresponding preprocessing scripts.
6. Run the desired training, segmentation or evaluation experiment.

The trained DeepLabv3+ checkpoints are not included due to their size and unverified redistribution permissions.

The performance comparison chart can be regenerated directly from the saved CSV results without retraining the network.

## Limitations

- Relatively small experimental dataset.
- Limited evaluation across different environmental conditions.
- Exact reproduction requires the original dataset splits and compatible network checkpoints.
- The reorganized portfolio implementation has not been fully retested.
- The application is an academic computer vision prototype and is not intended for deployment as a safety-critical fire detection system.

## Future Improvements

- Evaluation on larger and more diverse datasets
- Real-time video segmentation
- Lightweight segmentation architectures
- Automated hyperparameter optimization
- Improved robustness to lighting and environmental conditions
- Edge-device inference
- Automated testing and reproducible experiment configuration

## Dataset Attribution

Fire and Smoke Segmentation — raw-images v1

Source: https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation

Dataset provided through Roboflow Universe.

License: Creative Commons Attribution 4.0 International (CC BY 4.0), as specified in the original dataset documentation.

License details: https://creativecommons.org/licenses/by/4.0/

## Author

Izu Oghenetega

Mechatronics Engineering MSc Candidate

## Qualitative Evaluation

The trained DeepLabv3+ network was further evaluated through
visual inspection of predicted segmentation masks, ground-truth
annotations and prediction overlays.

### Best Performing Prediction

**Foreground F-measure: 0.976**

![Best Prediction](docs/best_prediction.png)

The predicted fire and smoke regions closely match the
ground-truth segmentation, demonstrating the network's ability
to distinguish both foreground classes from the background.

### Ground-Truth Annotation Discrepancy

**Foreground F-measure: 0.000**

![Annotation Discrepancy](docs/annotation_discrepancy.png)

Although the network identifies a visually apparent fire region,
the ground-truth mask appears empty. This produces a zero
F-measure despite a visually plausible prediction.

This example highlights the importance of dataset quality,
annotation verification and qualitative evaluation alongside
quantitative performance metrics.

The underlying cause of the annotation discrepancy has not
been independently verified.

### Challenging Foreground Prediction

**Foreground F-measure: 0.755**

![Worst Foreground Prediction](docs/worst_foreground_prediction.png)

This example illustrates difficulties in distinguishing smoke
from visually similar background regions, such as clouds,
as well as differences in predicted fire boundaries.

### Segmentation Colour Legend

- Black: Background
- Red: Fire
- Grey: Smoke

The input images originate from the Fire and Smoke Segmentation
dataset available through Roboflow Universe (CC BY 4.0).
Segmentation predictions and visualizations were generated
as part of this project.

### DeepLabv3+ Test Set Performance

| Metric | Score |
|---|---:|
| Global Pixel Accuracy | 96.94% |
| Mean Class Accuracy | 94.07% |
| Mean IoU | 86.40% |
| Weighted IoU | 94.32% |
| Mean Boundary F-score | 76.35% |

### Class-Level Performance

| Class | Accuracy | IoU | Boundary F-score |
|---|---:|---:|---:|
| Background | 97.95% | 96.93% | 86.74% |
| Fire | 95.27% | 80.29% | 73.57% |
| Smoke | 89.00% | 81.98% | 59.95% |

The network achieved a global pixel accuracy of 96.94%
and a mean Intersection over Union of 86.40%.

Although smoke segmentation achieved an IoU of 81.98%,
its lower boundary F-score highlights the difficulty of
accurately delineating diffuse smoke boundaries.

Detailed experimental metrics are available in:

- [Dataset Metrics](DeepLabv3+/DatasetMetrics.csv)
- [Class Metrics](DeepLabv3+/ClassMetrics.csv)
- [Confusion Matrix](DeepLabv3+/ConfusionMatrix.csv)