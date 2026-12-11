# PyAnalySeries Installer Dependencies

This folder contains actions that retrieve external dependencies required to build the PyAnalySeries installer.

Originally, the workflow would fetch these at the very beginning, in expectation that getting the requirements out of the way would simplify the code that followed. However, this approach did not hold in the multi-platform world, and attempting to pass (inject) down the dependencies ended up being very terse and hard to navigate.

Instead, the dependency inversion rather than dependency injection approach is used. The leaf stages — the steps that actually require these dependencies — invoke the download code. But they do not manage the busywork of dealing with network data transfer or file extraction, which is abstracted away into the actions you will find in this folder.

### Qt Installer Framework (IFW)

Qt Installer Framework is the packaging tool of choice. There are many ways of delivering multi-platform Python applications, and one of them may eventually replace the approach implemented here. The choice of Qt was based on its:

- interoperability between platforms
- ability to handle dependency installation, rather than requiring pre-packaging
- close relation to the tooling used for application development itself (PyQt UI Framework)

You can learn more about Qt Installer Framework at the following link:
[https://doc.qt.io/qtinstallerframework/index.html](https://doc.qt.io/qtinstallerframework/index.html)

### Micromamba

Micromamba was chosen as the translation device between:

- the Conda environment definitions used in the PyAnalySeries repository and 
- the environment required on the researcher's machine for PyAnalySeries to function. 

You can learn more about Micromamba at the following link:
[https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html)

## Licensing and Attribution

Bundling and distributing software comes with a set of challenges when it comes to attribution. The installer includes full text of source repository licenses for Qt IFW and Micromamba. Further, packages downloaded by Micromamba from Python package registries include relevant licenses.
