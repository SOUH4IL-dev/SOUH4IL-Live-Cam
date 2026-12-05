# Contributing to SOUH4IL-Live-Cam

Thank you for your interest in contributing to SOUH4IL-Live-Cam!

**Maintainer:** SOUH4IL-dev  
**Contact:** sohailkoutaya@gmail.com

---

## How to Submit Issues

1. Search existing issues before opening a new one to avoid duplicates.
2. Use a clear and descriptive title.
3. Include your operating system, Python version, and GPU/CPU details.
4. Describe the steps to reproduce the problem.
5. Attach relevant logs, screenshots, or error messages.
6. For security vulnerabilities, do **not** open a public issue — email sohailkoutaya@gmail.com directly.

## How to Submit Pull Requests

1. Fork the repository and create your branch from `premain`.
2. Make your changes in a focused, single-purpose branch.
3. Follow the code style guidelines below.
4. Run the pre-PR checklist (see below) before submitting.
5. Write a clear PR description explaining what you changed and why.
6. Link any related issue in the PR description.

### Branching Strategy

- **`premain`**: Push all changes here first. This protects `main` from accidental breakage. All testing happens on `premain`; changes merge to `main` only after thorough testing.
- **`experimental`**: Use this for large or potentially disruptive changes that need extended discussion before merging.

### Pre-Pull Request Checklist

Before opening a PR, verify the following:

#### Functionality

- **Realtime Faceswap**: Test with face enhancer **enabled** and **disabled**.
- **Map Faces**: Test with both options (**enabled** and **disabled**).
- **Camera Listing**: Verify that all cameras are listed accurately.

#### Stability

- **Realtime FPS**: Confirm there is no drop in real-time frames per second.
- **Boot Time**: Changes must not negatively impact application or real-time faceswap startup time.
- **GPU Overloading**: Run for a minimum of 15 minutes to confirm no GPU overloading or crashes.
- **App Performance**: The application must remain responsive with no lag.

## Code Style Guidelines

- Follow the existing code style and naming conventions in the file you are editing.
- Use clear, descriptive variable and function names.
- Keep functions small and focused on a single responsibility.
- Add comments only where the logic is non-obvious.
- Do not introduce new dependencies without prior discussion.
- Remove debug print statements and commented-out code before submitting.

## Contact

For questions, suggestions, or anything else:

**Email:** sohailkoutaya@gmail.com  
**GitHub:** [https://github.com/SOUH4IL-dev/SOUH4IL-Live-Cam](https://github.com/SOUH4IL-dev/SOUH4IL-Live-Cam)  
**Website:** [https://works-labs.vercel.app/](https://works-labs.vercel.app/)
