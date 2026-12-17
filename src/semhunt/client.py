"""Connection helpers on top of the official semtwin client."""
import os
import time
from pathlib import Path

from semtwin import Client, Session, TwinError


class PatientClient(Client):
    """Retries only refusals that the server says it did not execute (429 with Retry-After, 503)."""

    def request(self, method, path, **kw):
        for attempt in range(8):
            try:
                return super().request(method, path, **kw)
            except TwinError as e:
                retryable = e.status == 503 or (e.status == 429 and e.retry_after)
                if not retryable or attempt == 7:
                    raise
                time.sleep(min(e.retry_after or 2.0, 60.0))

    def restart(self, challenge):
        """New try of a started challenge (new seed). The server may refuse it."""
        r = self.request("POST", f"/v1/challenges/{challenge}/restart").json()
        return Session(self, r["id"], r["challenge"]["clock"], r["challenge"])


ENV_FILE = Path(__file__).resolve().parents[2] / ".env"      # git-ignored


def load_env(path=ENV_FILE):
    """Read KEY=value lines; variables that are already set win."""
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and v.strip() and not k.lstrip().startswith("#"):
                os.environ.setdefault(k.strip(), v.strip())


def register(url, team, operator, invite, path=ENV_FILE):
    """Register a new team and store the key and team code in ``path`` (owner-only), never printing them."""
    # Create the file first: the server shows the key once, so it must be writable before we ask.
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit(f"{path} already exists; not registering again over it") from None
    try:
        reg = Client.register(url, team, operator, invite=invite)
    except BaseException:
        os.close(fd)
        path.unlink()
        raise
    with os.fdopen(fd, "w") as f:
        f.write(f"SEMTWIN_URL={url}\nSEMTWIN_KEY={reg}\nSEMTWIN_TEAM_CODE={reg.team_code or ''}\n")


def save_env(url, key, team_code="", path=ENV_FILE):
    """Write the connection settings to ``path`` with owner-only permissions (replaces it)."""
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"SEMTWIN_URL={url}\nSEMTWIN_KEY={key}\nSEMTWIN_TEAM_CODE={team_code}\n")
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def from_env():
    load_env()
    url, key = os.environ.get("SEMTWIN_URL"), os.environ.get("SEMTWIN_KEY")
    if not url or not key:
        raise SystemExit("SEMTWIN_URL and SEMTWIN_KEY must be set (see README.md)")
    return PatientClient(url, key)
