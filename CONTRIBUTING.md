# Contributing to Mandarin Orange Defect Detection

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Enhancements](#suggesting-enhancements)

## Code of Conduct

This project adheres to a code of conduct that all contributors are expected to follow. Please be respectful and constructive in all interactions.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally
3. Set up the development environment (see [Development Setup](#development-setup))
4. Create a new branch for your changes
5. Make your changes
6. Test your changes
7. Submit a pull request

## Development Setup

### Prerequisites

- Python 3.7 or higher
- Git
- CUDA-compatible GPU (optional, for testing GPU functionality)

### Setup Steps

1. Clone your fork:
   ```bash
   git clone https://github.com/YOUR_USERNAME/Mandarin-Orange-defect-detection-and-tracking-using-YOLOX.git
   cd Mandarin-Orange-defect-detection-and-tracking-using-YOLOX
   ```

2. Initialize submodules:
   ```bash
   git submodule update --init --recursive
   ```

3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   cd YOLOX
   pip install -v -e .
   cd ..
   ```

5. Install development dependencies:
   ```bash
   pip install black flake8 pytest mypy
   ```

## How to Contribute

### Types of Contributions

We welcome various types of contributions:

- **Bug fixes**: Fix issues reported in the issue tracker
- **New features**: Add new functionality or capabilities
- **Documentation**: Improve or add documentation
- **Performance improvements**: Optimize code for better performance
- **Code refactoring**: Improve code quality and maintainability
- **Tests**: Add or improve test coverage
- **Examples**: Add usage examples or tutorials

### Contribution Workflow

1. **Check existing issues**: Look for existing issues or create a new one to discuss your proposed changes
2. **Fork and branch**: Create a new branch from `main` for your work
3. **Make changes**: Implement your changes following the coding standards
4. **Test**: Ensure all tests pass and add new tests if needed
5. **Commit**: Write clear, descriptive commit messages
6. **Push**: Push your changes to your fork
7. **Pull request**: Submit a pull request with a clear description

## Coding Standards

### Python Style Guide

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use [Black](https://github.com/psf/black) for code formatting
- Use [Flake8](https://flake8.pycqa.org/) for linting
- Maximum line length: 100 characters

### Code Formatting

Before submitting a pull request, format your code using Black:

```bash
black .
```

### Linting

Check your code with Flake8:

```bash
flake8 . --max-line-length=100 --exclude=venv,YOLOX,motpy
```

### Type Hints

- Use type hints for function parameters and return values
- Check types with mypy:
  ```bash
  mypy --ignore-missing-imports .
  ```

### Documentation

- Add docstrings to all functions, classes, and modules
- Use Google-style docstrings:
  ```python
  def function_name(param1: int, param2: str) -> bool:
      """Brief description of the function.

      Detailed description if needed.

      Args:
          param1: Description of param1
          param2: Description of param2

      Returns:
          Description of return value

      Raises:
          ValueError: Description of when this is raised
      """
      pass
  ```

### Naming Conventions

- **Variables and functions**: `snake_case`
- **Classes**: `PascalCase`
- **Constants**: `UPPER_CASE_WITH_UNDERSCORES`
- **Private methods/variables**: Prefix with single underscore `_private_method`

## Testing

### Running Tests

Currently, this project is building its test suite. When tests are available:

```bash
pytest tests/
```

### Writing Tests

- Write tests for all new functionality
- Place tests in the `tests/` directory
- Use descriptive test names that explain what is being tested
- Aim for high test coverage

### Test Structure

```python
def test_function_name():
    """Test description."""
    # Arrange
    input_data = ...

    # Act
    result = function_under_test(input_data)

    # Assert
    assert result == expected_output
```

## Pull Request Process

### Before Submitting

1. Ensure your code follows the coding standards
2. Run all tests and ensure they pass
3. Update documentation if needed
4. Add or update examples if applicable
5. Rebase your branch on the latest `main` branch

### Pull Request Description

Provide a clear description of your changes:

```markdown
## Description
Brief description of what this PR does

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code refactoring

## Testing
Describe how you tested your changes

## Checklist
- [ ] Code follows the project's coding standards
- [ ] Tests have been added/updated
- [ ] Documentation has been updated
- [ ] All tests pass
- [ ] No new warnings introduced
```

### Review Process

- At least one maintainer will review your PR
- Address any feedback or requested changes
- Once approved, a maintainer will merge your PR

## Reporting Bugs

### Before Reporting

- Check if the bug has already been reported in the issue tracker
- Try to reproduce the bug with the latest version
- Gather relevant information (OS, Python version, dependencies, etc.)

### Bug Report Template

```markdown
## Bug Description
Clear and concise description of the bug

## Steps to Reproduce
1. Step 1
2. Step 2
3. ...

## Expected Behavior
What you expected to happen

## Actual Behavior
What actually happened

## Environment
- OS: [e.g., Ubuntu 20.04]
- Python version: [e.g., 3.8.5]
- PyTorch version: [e.g., 1.9.0]
- CUDA version: [e.g., 11.1]

## Additional Context
Any additional information, screenshots, or error messages
```

## Suggesting Enhancements

### Enhancement Proposal Template

```markdown
## Feature Description
Clear description of the proposed feature

## Motivation
Why this feature would be useful

## Proposed Implementation
High-level description of how this could be implemented

## Alternatives Considered
Other approaches you've considered

## Additional Context
Any additional information or mockups
```

## Questions?

If you have questions about contributing, feel free to:
- Open an issue with the `question` label
- Reach out to the maintainers

## Recognition

Contributors will be recognized in the project documentation and release notes.

Thank you for contributing to making this project better!
