"""
Shared test fixtures and utilities for the reflection prep test suite.
"""

import importlib
import sys
import os
import pytest
import torch
import numpy as np


# ---------------------------------------------------------------------------
# Helper to import exercise modules whose directory names start with digits.
# Python doesn't allow 'from exercises.01_tensor_ops import ...' because
# identifiers can't start with a digit.  We use importlib instead.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _import_exercise(subdir: str, module_name: str = "exercise"):
    """Import an exercise module by directory name.

    Usage:
        mod = _import_exercise("01_tensor_ops")
        softmax = mod.softmax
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


# Make the helper available to all test modules via conftest
@pytest.fixture(scope="session")
def import_exercise():
    """Fixture that returns the _import_exercise helper."""
    return _import_exercise


# ---------------------------------------------------------------------------
# Common fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducibility before each test."""
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def device():
    """Return the appropriate device for testing."""
    return torch.device("cpu")


@pytest.fixture
def tolerance():
    """Return default tolerance dict for allclose comparisons."""
    return {"atol": 1e-5, "rtol": 1e-4}


@pytest.fixture
def loose_tolerance():
    """Return looser tolerance for operations with more numerical variance."""
    return {"atol": 1e-3, "rtol": 1e-3}
