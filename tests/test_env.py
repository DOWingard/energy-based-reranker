"""Tests for the fail-fast env-var contract."""

import pytest

from src.env import optional, require


@pytest.mark.cpu
def test_require_returns_value(monkeypatch):
    monkeypatch.setenv("SOME_VAR", "hello")
    assert require("SOME_VAR") == "hello"


@pytest.mark.cpu
def test_require_missing_raises_naming_var(monkeypatch):
    monkeypatch.delenv("ABSENT_VAR", raising=False)
    with pytest.raises(RuntimeError) as exc:
        require("ABSENT_VAR")
    assert "ABSENT_VAR" in str(exc.value)


@pytest.mark.cpu
def test_require_empty_string_raises(monkeypatch):
    monkeypatch.setenv("EMPTY_VAR", "")
    with pytest.raises(RuntimeError) as exc:
        require("EMPTY_VAR")
    assert "EMPTY_VAR" in str(exc.value)


@pytest.mark.cpu
def test_optional_returns_default_when_absent(monkeypatch):
    monkeypatch.delenv("MAYBE_VAR", raising=False)
    assert optional("MAYBE_VAR", default="fallback") == "fallback"


@pytest.mark.cpu
def test_optional_returns_value_when_present(monkeypatch):
    monkeypatch.setenv("MAYBE_VAR", "real")
    assert optional("MAYBE_VAR", default="fallback") == "real"


@pytest.mark.cpu
def test_optional_empty_returns_default(monkeypatch):
    monkeypatch.setenv("MAYBE_VAR", "")
    assert optional("MAYBE_VAR", default="fallback") == "fallback"
