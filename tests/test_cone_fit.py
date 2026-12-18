import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from semhunt.cone_fit import estimate


def burst(angle, blur, electrons, contrast=.45, seed=42):
    rng = np.random.default_rng(seed)
    y, x = np.indices((768, 1024))*13.33585
    c, s = np.cos(.489), np.sin(.489)
    u, v = c*x+s*y, c*y-s*x
    for i in range(4):
        r = np.hypot((u+rng.uniform(0, 770))%770-385, (v+rng.uniform(0, 770))%770-385)
        signal = np.where(r < 160, .75, np.where(r < 160+600*np.tan(np.deg2rad(angle)), .5+contrast, .5))
        n = electrons/4
        yield rng.poisson(gaussian_filter(signal, blur/13.33585)*n)/n


@pytest.mark.parametrize("angle", [6, 10, 15])
def test_flat(angle):
    result = estimate(list(burst(angle, 20, 80)), 13.33585e-9, .489)
    assert result["ok"], result
    assert np.rad2deg(result["angle"]) == pytest.approx(angle, rel=.08)


def test_no_signal():
    assert not estimate([np.zeros((512, 512))]*4, 13e-9, .489)["ok"]


@pytest.mark.parametrize("relative,scored,expect", [(.08, False, True), (.081, False, False), (.05, True, False)])
def test_agent(monkeypatch, relative, scored, expect):
    import json
    from pathlib import Path
    from semhunt import Scope, cone_collect
    from semhunt.agent import Toolbox, run
    from semhunt.agent.fake_task import make_fake
    from semhunt.agent.scripted import ScriptedModel
    session, _ = make_fake()
    name = ("hunt" if scored else "try-hunt")+"-cone-angle.json"
    session.challenge = json.loads((Path(__file__).parents[1]/"briefs"/name).read_text())
    monkeypatch.setattr(cone_collect, "flat_measure", lambda sc: dict(ok=True, relative=relative, angle=.132))
    tb = Toolbox(Scope(session), session.challenge)
    result = run(tb, ScriptedModel(), "")
    assert bool(result["submitted"]) == expect, result
    if expect:
        assert result["submitted"] == {"value": .132}


def test_saved_tilt_not_flat():
    from pathlib import Path
    from PIL import Image
    path = next((Path(__file__).parents[1]/"runs").glob("20261217-092446*"), None)
    if not path:
        pytest.skip("saved frames absent")
    images = [np.asarray(Image.open(path/f"{i:04d}.png")) for i in range(93, 101)]
    assert not estimate(images, 13.33585e-9, 5.794145)["ok"]


def test_level_acquisition(monkeypatch):
    from semhunt import cone_collect as cc
    from semhunt.agent.fake_task import make_fake
    s, _ = make_fake()
    s.enable_dose_charging()
    s.c.update(tilt=.44, srot=.2)
    read, send = s.readouts, s.set

    def readouts():
        ro = read()
        ro["panel"]["stageMeta"] = "eucentric"
        ro["stage"]["rot"] = .489
        if ro["mag"] >= 2000:
            ro["pixel"] = .127/ro["mag"]/1024
        return ro

    def checked(**kw):
        assert not {"wd", "stageZ", "rot"}.intersection(kw)
        if "tilt" in kw:
            assert kw["tilt"] == 0 and s.c["tilt"] == .44
        return send(**kw)

    monkeypatch.setattr(s, "set", checked)
    monkeypatch.setattr(s, "readouts", readouts)
    scope = cc.GuardedScope(s, max_writes=140)
    scope.limits["dwell"]["max"] = 10e-6
    monkeypatch.setattr(cc.cone, "tilted_test_area", lambda f: dict(x=-250e-6, y=80e-6, side_m=60e-6))
    images = list(burst(10, 20, 40))
    image = s.image

    def simulated():
        if s.c["mag"] < 2000:
            assert s.c["stageX"] != -250e-6
            return image()
        if s.c["mag"] == 9300:
            return images[scope.writes % 4]
        return image()

    def peaks(frame, central=False):
        d = (s.c["focus"]-s.c["wd"]+90e-6)*1e6
        split = 180*(s.c["stigX"]-.4)
        loss = 9*(s.c["stigY"]-.1)**2
        return (80*np.exp(-((d+np.array([split, -split]))/48)**2-loss)).tolist()

    monkeypatch.setattr(s, "image", simulated)
    monkeypatch.setattr(cc.cone, "pillar_peaks", peaks)
    monkeypatch.setattr(cc.vision, "robust_sharpness", lambda a: 1.)
    s.c.update(stigX=0., stigY=0.)
    scope.refresh()
    result = cc.flat_measure(scope)
    assert result["ok"], result
    assert result["angle"] == pytest.approx(np.deg2rad(10), rel=.08)
    assert scope.writes <= 140
