|coverage| |precommit_ci| |docs| |style| |version| |pyversions|


.. |docs| image:: https://readthedocs.com/projects/mirageoscience-geoapps/badge/?version=latest
    :alt: Documentation Status
    :target: https://mirageoscience-geoapps.readthedocs-hosted.com/en/latest/?badge=latest

.. |coverage| image:: https://codecov.io/gh/MiraGeoscience/geoapps/branch/main/graph/badge.svg
    :alt: Code coverage
    :target: https://codecov.io/gh/MiraGeoscience/geoapps

.. |style| image:: https://img.shields.io/badge/code%20style-black-000000.svg
    :alt: Coding style
    :target: https://github.com/pf/black

.. |version| image:: https://img.shields.io/pypi/v/geoapps.svg
    :alt: version on PyPI
    :target: https://pypi.python.org/pypi/geoapps/

.. |pyversions| image:: https://img.shields.io/pypi/pyversions/geoapps.svg
    :alt: Python versions
    :target: https://pypi.python.org/pypi/geoapps/

.. |precommit_ci| image:: https://results.pre-commit.ci/badge/github/MiraGeoscience/geoapps/main.svg
    :target: https://results.pre-commit.ci/latest/github/MiraGeoscience/geoapps/main
    :alt: pre-commit.ci status


**Geoapps** - Open-source applications in geosciences
=====================================================

.. image:: https://github.com/MiraGeoscience/geoapps/raw/v0.10.0-rc.2/docs/images/index_page.png
    :align: right
    :width: 50%


The **geoapps** project has been created by `Mira Geoscience`_ for the development and sharing of open-source
applications in geoscience. Users will be able to directly leverage the powerful visualization capabilities of
`Geoscience ANALYST`_ along with open-source code from the Python ecosystem.

.. _Mira Geoscience: https://mirageoscience.com/
.. _Geoscience ANALYST: https://mirageoscience.com/mining-industry-software/geoscience-analyst/


Documentation
^^^^^^^^^^^^^

- `Download the latest stable version at <https://github.com/MiraGeoscience/geoapps/archive/main.zip>`_
- `Getting started <https://mirageoscience-geoapps.readthedocs-hosted.com/en/stable/content/installation.html#installation>`_
- `Documentation <https://mirageoscience-geoapps.readthedocs-hosted.com>`_


Current sponsors
^^^^^^^^^^^^^^^^

- `Anglo American <http://www.angloamerican.ca/>`_
- `Barrick <https://www.barrick.com/English/home/default.aspx>`_
- `BHP <https://www.bhp.com/>`_
- `Cameco <https://www.cameco.com/>`_
- `Glencore <https://www.glencore.com/>`_
- `Mira Geoscience`_
- `Rio Tinto <https://www.riotinto.com/en>`_
- `Teck <https://www.teck.com/>`_
- `Vale <https://www.vale.com/canada>`_


Installation
^^^^^^^^^^^^
**geoapps** is currently written for Python 3.12 or higher.

Install with Pixi
-----------------

Use `Pixi <https://pixi.sh/>`_ 0.84.2 to install the locked Conda and PyPI
dependencies. Install external `uv <https://docs.astral.sh/uv/>`_ and keep both
commands on ``PATH``. Authenticate with ``pixi auth login mirageoscienceltd.jfrog.io``
using your own Artifactory credentials (see `README-dev.rst`_), then, from the root
of the sources, install the locked runtime environment and the local package with::

    pixi run --frozen --environment runtime install

The package is installed in editable mode. Keep the source directory in place.

To start the applications, execute the **Start_applications.bat** file, or run::

    pixi run --frozen --environment runtime start-notebook

Install with PyPI
-----------------

You should not install the package directly with ``pip``, as the app requires conda packages to run.
Still, you can install it in a conda environment without its dependencies (``--no-deps``).

From PyPI
~~~~~~~~~

To install the **geoapps** package published on PyPI::

    $ pip install --no-deps -U geoapps

From a Git tag or branch
~~~~~~~~~~~~~~~~~~~~~~~~
If the revision of the package is not on PyPI yet, you can install it from a Git tag::

    $ pip install --no-deps -U --force-reinstall https://github.com/MiraGeoscience/geoapps/archive/refs/tags/TAG.zip

Or to install the latest changes available on a given Git branch::

    $ pip install --no-deps -U --force-reinstall https://github.com/MiraGeoscience/geoapps/archive/refs/heads/BRANCH.zip

.. note::

    The ``--force-reinstall`` option is used to make sure the updated version
    of the sources is installed, and not the cached version, even if the version number
    did not change.

    The ``-U`` or ``--upgrade`` option is used to make sure to get the latest version,
    on not merely reinstall the same version.

    The option ``--no-deps`` is used to avoid installing the dependencies with pip,
    as they are expected to be already installed in the **Conda environment**.

Setup for development
^^^^^^^^^^^^^^^^^^^^^
To configure the development environment and tools, please see `README-dev.rst`_.

.. _README-dev.rst: README-dev.rst


License
^^^^^^^
MIT License

Copyright (c) 2020-2026 Mira Geoscience Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Third Party Software
^^^^^^^^^^^^^^^^^^^^
The geoapps Software may provide links to third party libraries or code (collectively "Third Party Software")
to implement various functions. Third Party Software does not comprise part of the Software.
The use of Third Party Software is governed by the terms of such software license(s).
Third Party Software notices and/or additional terms and conditions are located in the
`THIRD_PARTY_SOFTWARE.rst`_ file.

.. _THIRD_PARTY_SOFTWARE.rst: docs/THIRD_PARTY_SOFTWARE.rst
