import pytest
from semtwin import Client, TwinError
from semtwin import Registration

from semhunt.client import register


def test_register_saves_privately_and_never_overwrites(tmp_path, monkeypatch, capsys):
    reg = Registration("K" * 43)
    reg.team_code = "T" * 16
    calls = []
    monkeypatch.setattr(Client, "register", staticmethod(lambda *a, **k: calls.append(a) or reg))
    p = tmp_path / ".env"
    register("u", "t", "o", "i", p)
    assert "K" * 43 in p.read_text() and "T" * 16 in p.read_text()
    assert p.stat().st_mode & 0o777 == 0o600
    assert "KKK" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        register("u", "t", "o", "i", p)
    assert len(calls) == 1


def test_refused_registration_leaves_no_file(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise TwinError(403, "invalid invite code", "invalid_invite")
    monkeypatch.setattr(Client, "register", staticmethod(refuse))
    with pytest.raises(TwinError):
        register("u", "t", "o", "i", tmp_path / ".env")
    assert not (tmp_path / ".env").exists()
