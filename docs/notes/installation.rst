:orphan:

.. _installation:

Installation
============

Most functions in Kaolin use PyTorch with custom high-performance code in C++ and CUDA. For this reason,
full Kaolin functionality is only available for systems with an NVIDIA GPU, supporting CUDA. While it is possible to install
Kaolin on other systems, only a fraction of operations will be available for a CPU-only install.

Requirements
------------

* Linux, Windows, or macOS (CPU-only)
* Python >= 3.10, <= 3.14
* `CUDA <https://developer.nvidia.com/cuda-toolkit>`_ >= 11.8 (with 'nvcc' installed) See `CUDA Toolkit Archive <https://developer.nvidia.com/cuda-toolkit-archive>`_ to install older version.
* torch >= 2.5.1, <= 2.15.0 (source build version bounds)

Quick Start (Linux, Windows)
----------------------------
| Make sure any of the supported CUDA and torch versions below are pre-installed.
| The latest version of Kaolin can be installed with pip:

.. code-block:: bash

    $ pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-{TORCH_VER}_cu{CUDA_VER}.html

.. Note::
    Replace *TORCH_VER* and *CUDA_VER* with any of the compatible options below.


.. rst-class:: center-align-center-col

    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch / CUDA** | **cu118** | **cu121** | **cu124** | **cu126** | **cu128** | **cu129** |
    +==================+===========+===========+===========+===========+===========+===========+
    | **torch-2.8.0**  |           |           |           |     ✓     |     ✓     |     ✓     |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.7.1**  |     ✓     |           |           |     ✓     |     ✓     |           |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.7.0**  |     ✓     |           |           |     ✓     |     ✓     |           |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.6.0**  |     ✓     |           |     ✓     |     ✓     |           |           |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.5.1**  |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.5.0**  |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.4.1**  |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.4.0**  |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |     ✓     |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.3.1**  |     ✓     |     ✓     |           |           |           |           |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
    | **torch-2.3.0**  |     ✓     |     ✓     |           |           |           |           |
    +------------------+-----------+-----------+-----------+-----------+-----------+-----------+
   
For example, to install kaolin for torch 2.8.0 and CUDA 12.9:

.. code-block:: bash

    $ pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.8.0_cu129.html

You can check https://nvidia-kaolin.s3.us-east-2.amazonaws.com/index.html to see all the wheels available.

Installation from source
------------------------

.. Note::
    We recommend installing Kaolin into a virtual environment. For instance to create a new environment with `Anaconda <https://www.anaconda.com/>`_:
    
    .. code-block:: bash
    
        $ conda create --name kaolin python=3.9
        $ conda activate kaolin

1. Clone Repository
^^^^^^^^^^^^^^^^^^^

Clone and optionally check out an `official release <https://github.com/NVIDIAGameWorks/kaolin/tags>`_:

.. code-block:: bash

    $ git clone --recursive https://github.com/NVIDIAGameWorks/kaolin
    $ cd kaolin
    $ git checkout v0.18.0 # optional

2. Install dependencies
^^^^^^^^^^^^^^^^^^^^^^^

You can install the dependencies running:

.. code-block:: bash

    $ pip install -r tools/build_requirements.txt -r tools/viz_requirements.txt -r tools/requirements.txt

2. Test CUDA
^^^^^^^^^^^^

You can verify that CUDA is properly installed at the desired version with nvcc by running the following:

.. code-block:: bash

    $ nvidia-smi
    $ nvcc --version

3. Install Pytorch
^^^^^^^^^^^^^^^^^^

Follow `official instructions <https://pytorch.org>`_ to install PyTorch of a supported version.
Kaolin may be able to work with other PyTorch versions, but we only explicitly test within the version range 2.5.1 to 2.15.0.
See below for overriding PyTorch version check during install.

Here is how to install the latest Pytorch version supported by Kaolin for cuda 12.8:

.. code-block:: bash

    $ pip install torch==2.12.1 --extra-index-url https://download.pytorch.org/whl/cu128

4. Optional Environment Variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* If trying Kaolin with an unsupported PyTorch version, set: ``export IGNORE_TORCH_VER=1``
* If using heterogeneous GPU setup, set the architectures for which to compile the CUDA code, e.g.: ``export TORCH_CUDA_ARCH_LIST="7.0 7.5"``
* In some setups, there may be a conflict between cub available with cuda install > 11 and ``third_party/cub`` that kaolin includes as a submodule. If conflict occurs or cub is not found, set ``CUB_HOME`` to the cuda one, e.g. typically on Linux: ``export CUB_HOME=/usr/local/cuda-*/include/``


5. Install Kaolin
^^^^^^^^^^^^^^^^^

.. code-block:: bash

    $ python setup.py develop

.. Note::
    Kaolin can be installed without GPU, however, CPU support is limited and many CUDA-only functions will be missing.

Testing your installation
-------------------------

Run a quick test of your installation and version:

.. code-block:: bash

    $ python -c "import kaolin; print(kaolin.__version__)"

Running tests
^^^^^^^^^^^^^

For an exhaustive check, install testing dependencies and run tests as follows:

.. code-block:: bash

    $ pip install -r tools/ci_requirements.txt
    $ export CI='true' # on Linux
    $ set CI='true' # on Windows
    $ pytest --import-mode=importlib -s tests/python/

.. Note::
    These tests rely on CUDA operations and will fail if you installed on CPU only, where not all functionality is available.

.. _installation_experimental:

Experimental: building with ``kaolin_build.py``
-----------------------------------------------

.. warning::
    ``kaolin_build.py`` is experimental and its interface may change. The
    instructions in `Installation from source`_ above remain the official way to
    build and install Kaolin.

``kaolin_build.py`` builds Kaolin as a wheel and installs it into your active Python
environment, without replacing your PyTorch version. Install PyTorch first (see step 3
above), plus a C++ compiler, and Node.js >= 25 with npm for the viewer. The checkout
must include Git metadata.

.. code-block:: bash

    $ python kaolin_build.py doctor    # check that your environment is ready to build
    $ python kaolin_build.py install   # build (or reuse a cached wheel) and install

Commands
^^^^^^^^

``doctor``
    Checks your environment for missing build prerequisites. Run it first if a build fails.

``install``
    Builds a wheel and installs it, reusing a previously
    built wheel when the source and environment have not changed. Use ``--from PATH`` to
    install an existing wheel (or a directory of wheels) without building, e.g. one built
    on another machine with the same setup.

``build``
    Builds a wheel under ``dist/local/`` without installing it. Always recompiles.

``list``
    Shows the wheels in ``dist/local/`` and whether each is compatible with your environment.

``inspect <wheel>``
    Prints the build information embedded in a wheel.

Options
^^^^^^^

``--backend {auto,cpu,cuda}`` (default: ``auto``)
    ``auto`` follows how your PyTorch was built (CUDA or CPU). Use ``cpu`` for a CPU-only
    build (required on macOS), or ``cuda`` to force a CUDA build.

``--arch ARCH``
    CUDA compute capabilities to compile for, e.g. ``"8.6"`` or ``"8.6;9.0+PTX"``. By default
    they are detected from visible GPUs. Set it when building without a GPU (e.g. in a
    container or on a CI machine) or to target a different GPU than the one you have.
    Overrides ``TORCH_CUDA_ARCH_LIST``.

Examples:

.. code-block:: bash

    $ python kaolin_build.py install --backend cpu
    $ python kaolin_build.py build --backend cuda --arch "8.6;9.0+PTX"
    $ python kaolin_build.py install --from path/to/wheel-or-directory

Environment variables
^^^^^^^^^^^^^^^^^^^^^

``TORCH_CUDA_ARCH_LIST``, ``IGNORE_TORCH_VER``, ``CUDA_HOME``, ``CUB_HOME``, ``MAX_JOBS``
and the usual compiler variables (``CC``, ``CXX``, ``CFLAGS``, ``CXXFLAGS``, ``LDFLAGS``)
are respected. Set ``KAOLIN_SKIP_DASH_BUILD`` to skip the Node.js requirement and build
without the viewer.

Verifying
^^^^^^^^^

``install`` already checks that ``kaolin`` imports. To run the tests against the installed
wheel, from the repository root:

.. code-block:: bash

    $ python -m pip install -r tools/ci_requirements.txt
    $ export CI='true' # on Linux
    $ set CI='true' # on Windows
    $ python -I -m pytest --import-mode=importlib -s tests/python/

``-I`` and ``--import-mode=importlib`` keep the checkout off Python's import path, so the
tests use the installed wheel.
