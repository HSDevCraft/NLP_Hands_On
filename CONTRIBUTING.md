# Contributing to NLP Master Guide

Thank you for your interest in contributing to the NLP Master Guide! This document provides guidelines for contributing to this project.

## Table of Contents
- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Style Guidelines](#style-guidelines)
- [Pull Request Process](#pull-request-process)

## Code of Conduct

This project adheres to a code of conduct that all contributors are expected to follow:
- Be respectful and inclusive
- Welcome newcomers and help them get started
- Focus on constructive feedback
- Assume good intentions

## How Can I Contribute?

### Reporting Issues

Before creating an issue, please check if it already exists. When creating an issue:
- Use a clear and descriptive title
- Provide detailed steps to reproduce (if applicable)
- Include relevant module numbers and line references
- Suggest potential solutions if you have ideas

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When suggesting:
- Use a clear and descriptive title
- Explain why this enhancement would be useful
- Provide examples of how it would work
- Consider backward compatibility

### Content Contributions

We welcome contributions that:
- **Fix errors**: Typos, incorrect formulas, broken code examples
- **Add examples**: New code implementations, use cases, or explanations
- **Improve clarity**: Better explanations, diagrams, or restructuring
- **Update content**: New techniques, frameworks, or best practices
- **Add interview questions**: Real questions from recent interviews

### Code Contributions

When contributing code:
- Ensure all code is **fully runnable** (test it first!)
- Follow the existing code style (see Style Guidelines)
- Add comments explaining complex logic
- Include docstrings for functions and classes
- Provide usage examples where appropriate

## Style Guidelines

### Markdown Style

- Use ATX-style headers (`#`, `##`, `###`)
- Use fenced code blocks with language specifiers
- Keep lines under 100 characters where possible
- Use **bold** for emphasis, `code` for technical terms
- Include blank lines between sections

### Code Style

**Python:**
- Follow PEP 8 style guide
- Use type hints where appropriate
- Maximum line length: 100 characters
- Use descriptive variable names
- Add docstrings for all public functions/classes

**Example:**
```python
def calculate_attention(query: torch.Tensor, 
                        key: torch.Tensor,
                        value: torch.Tensor,
                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Compute scaled dot-product attention.
    
    Args:
        query: Query tensor (batch, heads, seq_len, d_k)
        key: Key tensor (batch, heads, seq_len, d_k)
        value: Value tensor (batch, heads, seq_len, d_v)
        mask: Optional attention mask
    
    Returns:
        Attention output (batch, heads, seq_len, d_v)
    """
    # Implementation here
```

### Mathematical Notation

- Use LaTeX-style math in code blocks for complex formulas
- Provide intuitive explanations alongside equations
- Include variable definitions
- Show worked examples where helpful

### Interview Content Style

- **Quick Revision Summaries**: Concise tables with key concepts
- **Interview Flashpoints**: Q&A format with direct answers
- **Comparison Tables**: Side-by-side feature comparisons
- **One-liners**: Single-sentence concept summaries

## Pull Request Process

### Before Submitting

1. **Test your changes**: Run all code examples to ensure they work
2. **Check formatting**: Ensure markdown renders correctly
3. **Update references**: If you add new sections, update the Table of Contents
4. **Review related modules**: Ensure consistency across modules

### Submission Steps

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature-name`)
3. Make your changes following the style guidelines
4. Commit with clear, descriptive messages
5. Push to your fork
6. Open a Pull Request with:
   - Clear title describing the change
   - Detailed description of what changed and why
   - Reference to any related issues
   - Screenshots (if applicable for visual changes)

### PR Review Process

- Maintainers will review your PR within 1-2 weeks
- Address any requested changes
- Once approved, a maintainer will merge your PR
- Your contribution will be acknowledged in the repository

### Commit Message Guidelines

Use clear, imperative commit messages:

```
✅ Good:
- "Add Flash Attention implementation to Module 12"
- "Fix BLEU score calculation in evaluation module"
- "Update vLLM configuration examples"

❌ Bad:
- "Update file"
- "Fixed stuff"
- "Changes"
```

## Module-Specific Guidelines

### Modules 01-03 (Fundamentals)
- Focus on clarity for beginners
- Include visual ASCII diagrams where helpful
- Provide step-by-step code walkthroughs

### Modules 04-06 (Deep Learning)
- Include mathematical derivations
- Show both from-scratch and library implementations
- Explain architectural choices

### Modules 07-08 (Applied NLP)
- Emphasize production-ready code
- Include error handling
- Show real-world use cases

### Modules 09-11 (Production)
- Focus on scalability and reliability
- Include monitoring and observability
- Provide deployment examples

### Modules 12-15 (Architect Level)
- Target senior/staff/architect roles
- Include system design considerations
- Provide cost/performance trade-off analyses
- Reference recent papers and techniques (2023-2024)

## Questions?

If you have questions about contributing:
- Open a GitHub Discussion
- Check existing issues and PRs
- Review the README.md for project overview

## Recognition

All contributors will be acknowledged in the project. Significant contributions may be highlighted in release notes.

---

Thank you for helping make the NLP Master Guide better for everyone! 🚀
