# Self-Supervised Learning for Robust Plant Disease Recognition in Agriculture 4.0

## Manuscript
Research accompanying the manuscript submitted to Scientific Reports.

## Research overview
Comparison of SimCLR and BYOL for tomato disease recognition using
ResNet18, ResNet50, MobileNetV2, and Vision Transformer architectures.

The study evaluates classification performance, robustness, ROC/AUC/EER,
external-domain generalization, and computational efficiency.

## Dataset
Original tomato classification dataset:
- Training: 28,197 images
- Validation: 500 images
- Testing: 500 images
- Classes: 9 tomato diseases and 1 healthy class

Original images are not redistributed in this repository.
Dataset source, licensing, and download instructions must be documented
before publication.

## Repository contents
- code/: Research and evaluation scripts
- results/: Numerical experiment results (CSV)
- figures/: Research visualizations (PNG)

## Experimental environment
- Python 3.11
- PyTorch 2.7.1
- torchvision 0.22.1
- NVIDIA Tesla P40 GPU

Other dependencies and exact reproduction instructions require verification.

## Important external OOD limitation
A previous exact-hash screening indicated potential overlap between
the external OOD dataset and the original source dataset.

The precise overlap counts require verification against the original
dataset manifests. Therefore, the external OOD results should not
be described as fully independent or overlap-free.

## Reproducibility notes
The included code is a selected research-script collection.
Server-specific paths were replaced in these copies, but end-to-end
execution has not yet been independently verified.

Model checkpoints and original datasets are not included in this version.
Large checkpoint files require separate archival arrangements.

## Availability
Repository URL and any permanent dataset/checkpoint archive links will
be added once those resources are publicly available.

## Publication status
Prepared for research transparency and manuscript data availability.
