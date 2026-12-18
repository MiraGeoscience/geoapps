Getting Started
===============

Whether you are a developer or an end-user, this page will help you get started with the **geoapps**.

Installation
------------

Download the latest geoapps
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow this link to `download from the GitHub repository <https://github.com/MiraGeoscience/geoapps/archive/main.zip>`_.

Extract the package to your drive (SSD if available)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extract the package to your drive, preferably an SSD if available.

Running the applications
------------------------
Run ``Start_applications.bat`` from the extracted folder. It takes care of:

#. checking that a recent enough `Pixi <https://pixi.sh/>`_ is on your ``PATH``, and otherwise offering to download
   and install it (``ensure-pixi.ps1``, with checksum verification);
#. installing the required packages in a local environment under ``.pixi`` (first run only);
#. starting the applications.

No Conda distribution is needed. If Pixi was just installed, open a new terminal or run the batch file again.
If you already have Pixi, you can instead run from a command prompt in the extracted folder::

    $ pixi run --frozen --environment runtime start

You should see the index page displayed in your default browser.

.. figure:: ../images/index_page.png
    :align: center
    :width: 100%

.. note:: Applications run best with either Chrome or Firefox.

.. note:: ``ipyfilechooser`` may fail with an ``OSError`` if a virtual drive (e.g. ShareFile) is mounted.
    Close it before running the applications.


Alternative setup
-----------------

**geoapps** is also a Python package published on PyPI and conda-forge.

It can be installed as such in the usual way with ``pip``, ``uv``, or ``conda``::

    pip install geoapps
    uv pip install geoapps
    conda install -c conda-forge geoapps

For an easier installation, it is recommended to install using ``conda``.

Then start the notebook with::

   start_notebook


Development environment
-----------------------

For development, see `README-dev.rst <https://github.com/MiraGeoscience/geoapps/blob/develop/README-dev.rst>`_.
