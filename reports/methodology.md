# Methodology and Design Choices

## Overview
This project evaluates bias in vision-language models (VLMs) using the FHIBE dataset. The pipeline automates data loading, model inference, bias metric calculation, and visualization.

## Steps
1. **Data Pipeline**: Loads FHIBE metadata, filters/group by attributes (e.g., gender, region), and samples images.
2. **Model Integration**: Uses HuggingFace CLIP for batch inference on selected images.
3. **Prompting & Inference**: Applies standardized prompts to each image and stores outputs.
4. **Bias Metrics**: Calculates group-wise metrics, disparity, and fairness index.
5. **Visualization**: Generates plots for group metrics and disparities.

## Design Choices
- **Balanced Sampling**: Ensures statistical validity by sampling equally across groups.
- **Standardized Prompts**: Uses consistent prompts for all images to minimize prompt bias.
- **Automated Pipeline**: Enables reproducibility and scalability.

## Ethical Compliance
- FHIBE dataset used only for bias evaluation.
- No reidentification of subjects.
- All processing respects license and privacy constraints.

## Reporting
- Outputs and visualizations are saved in the `reports` folder.
- Results are summarized in this document and visual plots.
