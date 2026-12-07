Getting Started
===============

Whether you are a developer or an end-user, this page will help you get started with the **geoapps**.

Installation
------------

Install Pixi
~~~~~~~~~~~~

Install `Pixi <https://pixi.sh/>`_ (version 0.84.2 or newer) and
`uv <https://docs.astral.sh/uv/>`_, and make sure both commands are available on your ``PATH``.

.. note:: Pixi installs all the dependencies of **geoapps** from the conda-forge repository,
    which has no restriction for commercial use. No Conda distribution (Miniforge, Anaconda, ...)
    is needed.

Download the latest geoapps
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow this link to `download from the GitHub repository <https://github.com/MiraGeoscience/geoapps/archive/main.zip>`_.

Extract the package to your drive (SSD if available)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extract the package to your drive, preferably an SSD if available.

.. figure:: ../images/extract.png
    :align: center
    :width: 50%


Install the environment
~~~~~~~~~~~~~~~~~~~~~~~

From a command prompt at the root of the extracted folder, run::

    $ pixi run --frozen --environment runtime install

The same command can be used to install or update **geoapps**.
Pixi creates a dedicated environment inside the ``.pixi`` folder of the extracted package,
to prevent conflicts with other software that may rely on Python.


Running the applications
------------------------
At this point, you will have all required packages to run the applications:

Run ``Start_Applications.bat``

.. figure:: ../images/run_applications.png
    :align: center
    :width: 50%

You should see the index page displayed in your default browser.

.. figure:: ../images/index_page.png
    :align: center
    :width: 100%

.. note:: Applications run best with either Chrome or Firefox.


From PyPI
---------

The **geoapps** can also be installed directly from PyPI without its dependencies,
in an environment that already provides them::

    $ pip install --no-deps geoapps

To install the latest development version of **geoapps**, you can use ``pip`` with the
latest GitHub ``develop`` branch::

    $ pip install --no-deps git+https://github.com/MiraGeoscience/geoapps.git@develop

To work with **geoapps** source code in development, clone the repository from GitHub
and follow the instructions of the `README-dev.rst <https://github.com/MiraGeoscience/geoapps/blob/develop/README-dev.rst>`_ file::

    $ git clone https://github.com/MiraGeoscience/geoapps.git

.. note:: The Jupyter-Notebook applications can be `downloaded from source <https://github.com/MiraGeoscience/geoapps/archive/develop.zip>`_ :

    .. figure:: ../images/download.png
        :align: center
        :width: 200
