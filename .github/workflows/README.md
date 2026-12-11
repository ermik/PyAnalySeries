# Workflows

## Test

Test workflow utilizes `unittest` module embedded with Python interpreter to run available test files from the GitHub Actions CI environment.

## Build

Build workflow packages Python source code alongside a self-expanding (using `micromamba`) application bundle created with Qt Installer Framework.

This is very similar to how PyAnalySeries has been previously used without the installer. Most commonly, a `python` interpreter requirement paired with `conda` or another package manager is used to re-create what is essentially the PyAnalySeries developer environment. Researchers then launch the application by directly targeting the application entry point using the Python executable.

Micromamba is a way to encode this approach behind a user-friendly installer / wizard. While it is not the most sophisticated choice, it limits the maintenance burden by reusing both the (a) existing configurations and (b) the install procedure which most maintainers, developers, and researchers will already have some familiarity with.

For more information refer to [build dependency README](../actions/build/fetch/README.md) as well as build workflow and action files themselves.
