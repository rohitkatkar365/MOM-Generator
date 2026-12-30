import pytest


@pytest.fixture(autouse=True)
def no_pacing(monkeypatch):
    """Tests must never really wait for the free-tier token pacer."""
    from src import llm
    monkeypatch.setattr(llm.pacer, "tpm", 0)
