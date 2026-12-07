Getting Started
===============

Whether you are a developer or an end-user, this page will help you get started with the **geoapps**.

Installation
------------

Install Pixi
~~~~~~~~~~~~

Install `Pixi <https://pixi.sh/>`_ and `uv <https://docs.astral.sh/uv/>`_, both on your ``PATH``.
No Conda distribution is needed.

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

From a command prompt in the extracted folder, install or update with::

    $ pixi run --frozen --environment runtime install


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

**geoapps** can also be installed from PyPI, in an environment that already provides its dependencies::

    $ pip install --no-deps geoapps

To install the latest development version of **geoapps**, you can use ``pip`` with the
latest GitHub ``develop`` branch::

    $ pip install --no-deps git+https://github.com/MiraGeoscience/geoapps.git@develop

For development, see `README-dev.rst <https://github.com/MiraGeoscience/geoapps/blob/develop/README-dev.rst>`_.

.. note:: The Jupyter-Notebook applications can be `downloaded from source <https://github.com/MiraGeoscience/geoapps/archive/develop.zip>`_ :

    .. figure:: ../images/download.png
        :align: center
        :width: 200
