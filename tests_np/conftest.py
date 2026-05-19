"""
Shared fixtures for the NumPy port test suite (tests_np/).

Mirrors tests/conftest.py but loads `exercise_np.py` instead of `exercise.py`
and seeds only NumPy (no torch involved anywhere in the NumPy track).
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _import_exercise_np(subdir: str, module_name: str = "exercise_np"):
    """Import a NumPy exercise module by directory name.

    Usage:
        mod = _import_exercise_np("02_attention")
        scaled_dot_product_attention = mod.scaled_dot_product_attention
    """
    package_path = os.path.join(_PROJECT_ROOT, "exercises", subdir)
    module_file = os.path.join(package_path, f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(
        f"exercises.{subdir}.{module_name}", module_file,
        submodule_search_locations=[package_path],
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def import_exercise_np():
    return _import_exercise_np


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Seed NumPy before every test so np_nn.Linear init is deterministic."""
    np.random.seed(42)


@pytest.fixture
def tolerance():
    return {"atol": 1e-5, "rtol": 1e-4}


@pytest.fixture
def loose_tolerance():
    return {"atol": 1e-3, "rtol": 1e-3}
