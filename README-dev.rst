Setup for development
=====================

.. contents:: Table of Contents
   :local:
   :depth: 2

Prerequisites
^^^^^^^^^^^^^

* `Pixi <https://pixi.sh/>`_ 0.84.2 and `uv <https://docs.astral.sh/uv/>`_, both on ``PATH``.
* `Git LFS <https://git-lfs.com/>`_.
* `prek <https://prek.j178.dev/>`_ for the Git hooks.
* Mira Artifactory credentials::

      pixi auth login mirageoscienceltd.jfrog.io

  Never commit credentials. Without credentials, comment out ``extra-index-urls``
  in ``pixi.toml`` and run ``pixi lock`` (do not commit these changes).

For the IDE, use the interpreter in ``.pixi/envs/default`` and exclude ``.pixi`` from indexing
(see `JetBrains integration <https://pixi.prefix.dev/latest/integration/editor/jetbrains/>`_).

Install and test
^^^^^^^^^^^^^^^^

::

    pixi install --locked -e py312
    pixi run --frozen -e py312 install
    pixi run --frozen -e py312 test

Use ``py313`` or ``py314`` for other Python versions, or ``pixi run test-pyvers`` for all.
The ``runtime`` environment has no test tools. To start the notebooks::

    pixi run --frozen -e runtime start-notebook

To install into Geoscience ANALYST, see `geoapps-install <https://github.com/MiraGeoscience/geoapps-install>`_.

Local sibling checkouts
^^^^^^^^^^^^^^^^^^^^^^^

Run the tests against sibling checkouts (all by default, or a subset)::

    pixi run -e py312 test-local
    pixi run -e py312 test-local "geoh5py simpeg-drivers"

To keep them installed in the ``default`` (IDE) environment::

    pixi run use-local-deps

The next ``pixi run`` (without ``--as-is``) restores the locked packages.

Documentation
^^^^^^^^^^^^^

::

    git lfs pull
    pixi run --frozen -e docs build-docs

Builds ``docs`` into ``docs/_build/html``. Read the Docs uses the same task.

Updating dependencies
^^^^^^^^^^^^^^^^^^^^^

Keep ``pyproject.toml``, ``pixi.toml`` and ``recipe.yaml`` aligned, then run ``pixi lock``
(or ``pixi update``) and commit ``pixi.lock``.

Mira packages are under the ``mira-pypi`` feature: use git sources on development branches,
and published versions for releases. ``tests/pixi_lock_test.py`` checks that only these
packages come from PyPI; everything else must come from Conda.

Git hooks
^^^^^^^^^

::

    prek install -t prepare-commit-msg -t commit-msg -t pre-commit -f --prepare-hooks
    prek run --all-files

Commit messages must reference the JIRA issue of the branch.
Pylint runs in the ``lint`` environment, which adds the optional ``gdal``, ``fiona``
and ``shapely``::

    pixi run --frozen -e lint lint geoapps tests

Tests
^^^^^

Tests live under ``tests``, in files ending with ``_test.py``.


Copyright
^^^^^^^^^
Copyright (c) 2020-2026 Mira Geoscience Ltd.
