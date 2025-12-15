# Contributing to IFSR

Thank you for your interest in contributing to IFSR! We welcome contributions from the community.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Your environment (OS, Python version, GPU, etc.)
- Relevant logs or error messages

### Suggesting Enhancements

For feature requests or enhancements:
- Open an issue with the "enhancement" label
- Describe the use case and benefits
- Provide examples if possible

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/your-feature-name`
3. **Make your changes**: Follow code style guidelines below
4. **Add tests**: Ensure your code is tested
5. **Run tests**: `pytest tests/`
6. **Commit**: Use clear, descriptive commit messages
7. **Push**: `git push origin feature/your-feature-name`
8. **Open a PR**: Describe your changes and reference related issues

## Code Style

### Python

We follow PEP 8 with some modifications:
- Line length: 100 characters
- Use Black for formatting: `black src/`
- Use type hints where appropriate
- Add docstrings for all functions/classes

Example:
```python
def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> Dict[str, float]:
    """
    Train model for one epoch.
    
    Args:
        model: The model to train
        dataloader: Training data loader
        optimizer: Optimizer instance
        config: Training configuration
        
    Returns:
        metrics: Dictionary of training metrics
    """
    # Implementation
    pass
```

### Documentation

- Use Markdown for documentation files
- Keep README.md concise, detailed info in docs/
- Add docstrings for all public APIs
- Update CHANGELOG.md for notable changes

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/IFSR-project.git
cd IFSR-project

# Create development environment
conda create -n ifsr-dev python=3.10
conda activate ifsr-dev

# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_edge_penalty.py

# Run with coverage
pytest --cov=src tests/
```

## Adding New Features

### Checklist for New Features

- [ ] Code follows style guidelines
- [ ] Tests added and passing
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] Example added (if applicable)
- [ ] No breaking changes (or documented)

### Example: Adding a New Loss Component

1. Create module in `src/training/`
2. Add tests in `tests/training/`
3. Update `train_ifsr.py` to integrate
4. Add configuration options to `ifsr_config.yaml`
5. Document in `docs/METHOD.md`
6. Add example usage to `examples/`

## Code Review Process

1. **Automated checks**: GitHub Actions run tests and linting
2. **Maintainer review**: A maintainer will review your PR
3. **Discussion**: Address any feedback or questions
4. **Approval**: Once approved, your PR will be merged

## Questions?

Feel free to open an issue with the "question" label or reach out to the maintainers.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to IFSR! 🙏
