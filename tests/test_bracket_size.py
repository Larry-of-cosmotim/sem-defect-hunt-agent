import json
import sys
from pathlib import Path

import pytest

from semhunt.agent.fake_task import make_fake

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import bracket_size as b
sys.path.pop(0)

ID = "try-hunt-particle-size"


def test_guard():
    with pytest.raises(SystemExit):
        b.main(["hunt-particle-size", "--restart"], object())
    s, d = make_fake(0, "measure")
    d.update(id=ID, scored=True)
    with pytest.raises(b.Stop):
        b.run(s, d, None, [])
    d.update(scored=False)
    s.challenge = {"id": "hunt-particle-size"}
    with pytest.raises(b.Stop):
        b.run(s, d, None, [])


@pytest.mark.slow
def test_recovery(tmp_path):
    bias = .0173
    for _ in range(3):
        s, d = make_fake(0, "measure")
        d.update(id=ID)
        s.challenge = d
        log = b.RunLog("bracket-"+ID, tmp_path)

        def judge(value):
            events = [json.loads(l) for l in (log.dir / "events.jsonl").read_text().splitlines()]
            measurement = next(e["result"].get("raw_m", e["result"]["value_m"]) for e in events if e.get("name") == "measure")
            s.answers.append(value)
            ok = abs(value/(measurement*(1+bias))-1) <= .04
            return {"correct": ok, "attempts_left": 3-len(s.answers)}

        s.submit = judge
        rows = b.history(tmp_path, ID)
        n = len(rows)
        result = b.run(s, d, log, rows)
        assert result["low"] <= bias <= result["high"]
        assert 1 <= len(rows)-n == len(s.answers) <= 3
        assert all(not r["verdict"]["correct"] for r in rows[n:-1])
        assert len(rows[-1]["frames"]) == 3
        assert all((log.dir / f).exists() for f in rows[-1]["frames"])
    assert b.main([ID, "--root", str(tmp_path)]) == result
    assert result["high"]-result["low"] < .002


@pytest.mark.parametrize("bias", [-.019, .019])
def test_square_interval(bias):
    task = "try-hunt-patch-unetched"
    rows = []
    for _ in range(3):
        for remaining in (3, 2, 1):
            prior = b.analyse(task, rows)
            cut = 1 + prior["low"] + (prior["high"] - prior["low"])/(remaining+1)
            sent = 21e-6 * .97 * cut
            ok = abs(sent / (21e-6 * (1+bias)) - 1) <= .03
            rows.append(dict(challenge=task, definition="brightness", tolerance=.03,
                             sent_m=sent, measured_m=21e-6, verdict={"correct": ok}))
            if ok:
                break
    result = b.analyse(task, rows)
    assert result["low"] <= bias <= result["high"]
    assert result["high"]-result["low"] < .001


def test_angle_bracket(tmp_path, monkeypatch):
    from semhunt import cone_collect
    name = "try-hunt-cone-angle"
    s, _ = make_fake()
    s.challenge = json.loads((Path(__file__).parents[1]/"briefs"/(name+".json")).read_text())
    monkeypatch.setattr(cone_collect, "flat_measure", lambda sc: dict(ok=True, relative=.04, angle=.1))
    s.submit = lambda value: dict(correct=bool(abs(value/.107-1) <= .10))
    rows = []
    result = b.run(s, s.challenge, b.RunLog("bracket-"+name, tmp_path), rows)
    assert result["low"] <= .07 <= result["high"]
    assert len(rows) == 3
