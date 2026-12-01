import pytest


@pytest.fixture(autouse=True)
def ignore_personal_environment_file(monkeypatch) -> None:
    monkeypatch.setattr("dexter.runtime.load_environment", lambda: None)