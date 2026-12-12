"""Keep workstation settings, real model calls and personal notes out of unit tests."""

import pytest


@pytest.fixture(autouse=True)
def isolated_lab_defaults(monkeypatch):
    for key in ("RKNN_TARGET", "RKNN_LAB_OLLAMA_MODEL", "RKNN_LAB_OLLAMA_PORT", "RKNN_LAB_KNOWLEDGE_DIR"):
        monkeypatch.delenv(key, raising=False)
