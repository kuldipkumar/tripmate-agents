"""pytest fixtures shared by all tests.

A *fixture* is a function pytest calls for you and passes into any test that names it as a
parameter: `def test_x(h): ...` receives a fresh Harness. This is dependency injection.
"""
import os

os.environ.setdefault("TRIPMATE_FORCE_MODEL", "fake")   # tests never call real models

import pytest

from tripmate.harness.core import build_harness
from tripmate.harness.tracing import Tracer


@pytest.fixture
def h():
    return build_harness(force_model="fake", tracer=Tracer(to_disk=False))
