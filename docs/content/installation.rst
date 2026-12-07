Getting Started
===============

Whether you are a developer or an end-user, this page will help you get started with the **geoapps**.

Installation
------------

Install Pixi
~~~~~~~~~~~~

Install `Pixi <https://pixi.sh/>`_ and keep it on your ``PATH``.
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


Running the applications
------------------------
Run ``Start_Applications.bat``, or from a command prompt in the extracted folder::

    $ pixi run --frozen --environment runtime start

The first run installs the required packages.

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

**geoapps** is also published on PyPI. You should not install it from PyPI alone,
as the app requires conda packages to run.
Still, you can install it in a conda environment without its dependencies (``--no-deps``)::

    $ pip install -U --no-deps geoapps

For development, see `README-dev.rst <https://github.com/MiraGeoscience/geoapps/blob/develop/README-dev.rst>`_.
