# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2025-12-11

### Added
- Initial release of IFSR (Interpretable Feature-Space Regularization)
- Core IFSR training module with Edge Penalty Loss
- Cross-Layer Transcoder (CLT) loading utilities
- Batch attribution analysis for MNLI
- Error edge detection algorithm
- MNLI evaluation script
- Comprehensive documentation (METHOD.md, RESULTS.md)
- Example configuration files
- Quick start guide
- Installation scripts
- Unit tests for core components

### Results
- Achieved 90.43% accuracy on MNLI validation_matched
- +13.81% improvement over baseline SFT (76.62%)
- Demonstrated scalability from 5k to 373k training samples
- Verified stable training with λ=0.15

### Features
- ✅ Automated error edge identification
- ✅ Feature-level interpretability via CLT
- ✅ Configurable penalty weight (λ)
- ✅ Multi-GPU training support
- ✅ Mixed precision training
- ✅ Checkpoint saving and resuming
- ✅ Validation-based early stopping

## [Unreleased]

### Planned
- Multi-task IFSR training
- Larger model support (Gemma-7B, Llama-13B)
- Additional NLI datasets (SNLI, ANLI)
- Feature visualization tools
- Interactive Jupyter notebook tutorials
- WandB integration for experiment tracking
- Docker container for easy deployment

### In Progress
- Comprehensive test suite
- API documentation
- Error edge transferability analysis
