from types import SimpleNamespace

from assist_core import Config, Pipeline, Baseline, Det


def make_obj(Z=5.0, X=0.0, ttc=2.0):
    return SimpleNamespace(
        cls="person",
        Z=Z,
        X=X,
        ttc=ttc
    )


def test_full_mode_uses_ttc():
    cfg = Config(risk_mode="full")
    pipeline = Pipeline(cfg)

    obj = make_obj(Z=5.0, X=0.0, ttc=2.0)
    risk, level = pipeline._risk(obj)

    assert risk > 0
    assert level in ("low", "medium", "critical")


def test_no_ttc_mode_ignores_ttc():
    cfg = Config(risk_mode="no_ttc")
    pipeline = Pipeline(cfg)

    obj_with_ttc = make_obj(Z=5.0, X=0.0, ttc=1.0)
    obj_without_ttc = make_obj(Z=5.0, X=0.0, ttc=None)

    risk1, level1 = pipeline._risk(obj_with_ttc)
    risk2, level2 = pipeline._risk(obj_without_ttc)

    assert risk1 == risk2
    assert level1 == level2


def test_distance_only_ignores_lateral_position():
    cfg = Config(risk_mode="distance_only")
    pipeline = Pipeline(cfg)

    obj_center = make_obj(Z=5.0, X=0.0, ttc=None)
    obj_side = make_obj(Z=5.0, X=10.0, ttc=None)

    risk1, level1 = pipeline._risk(obj_center)
    risk2, level2 = pipeline._risk(obj_side)

    assert risk1 == risk2
    assert level1 == level2


def test_distance_only_ignores_ttc():
    cfg = Config(risk_mode="distance_only")
    pipeline = Pipeline(cfg)

    obj1 = make_obj(Z=5.0, X=0.0, ttc=1.0)
    obj2 = make_obj(Z=5.0, X=0.0, ttc=None)

    risk1, level1 = pipeline._risk(obj1)
    risk2, level2 = pipeline._risk(obj2)

    assert risk1 == risk2
    assert level1 == level2


def test_invalid_risk_mode_raises_error():
    cfg = Config(risk_mode="invalid")
    pipeline = Pipeline(cfg)

    obj = make_obj()

    try:
        pipeline._risk(obj)
    except ValueError:
        pass
    else:
        assert False, "Invalid risk mode should raise ValueError"


def test_baseline_tracks_announced_detections():
    cfg = Config()
    cfg.baseline_range = 100.0
    cfg.baseline_interval = 0.0

    baseline = Baseline(cfg)

    box = (500, 100, 600, 200)
    det = Det("person", box, 0.9)

    msg, count, drawn = baseline.step(0.0, [det])

    assert msg is not None
    assert count == 1
    assert len(drawn) == 1
    assert len(baseline.mentioned) == 1
    assert baseline.mentioned[0] == ("person", box)


def test_baseline_clears_mentioned_when_no_alert():
    cfg = Config()
    cfg.baseline_range = 100.0
    cfg.baseline_interval = 0.0

    baseline = Baseline(cfg)

    det = Det("person", (500, 100, 600, 200), 0.9)

    baseline.step(0.0, [det])
    msg, count, drawn = baseline.step(1.0, [])

    assert msg is None
    assert count == 0
    assert baseline.mentioned == []