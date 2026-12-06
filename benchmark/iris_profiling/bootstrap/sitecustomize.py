"""Loaded only when the profiling runner puts this directory on PYTHONPATH."""

import os

if os.environ.get("IRIS_PROFILE_BOOT"):
    from benchmark.iris_profiling.probe import install

    install()
