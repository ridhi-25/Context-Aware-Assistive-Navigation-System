from assist_core import Config, Det, Pipeline

cfg = Config(
    smooth=False,
    min_updates=1,
    min_age_critical=1,
    top_k=2,
    global_gap=0.0,
    rank_alerts=True
)

pipe = Pipeline(cfg)

def make_person(X, Z):
    h = cfg.fy * 1.69 / Z
    bottom = cfg.cy + cfg.fy * 1.65 / Z
    top = bottom - h
    center = cfg.cx + X * cfg.fx / Z
    return Det("person", (center - 40, top, center + 40, bottom), 0.95)

detections = [
    make_person(-0.8, 6.0),
    make_person(0.8, 6.0)
]

res = pipe.step(0.0, detections)

print("Number of detected objects:", len(res.objs))
print("Number of generated alerts:", len(res.alerts))

for alert in res.alerts:
    print(alert)

assert len(res.alerts) == 2, "Expected two alerts in the same frame"
assert res.alerts[0]["tid"] != res.alerts[1]["tid"]
assert res.message == res.alerts[0]["message"]

print("\nMULTI-ALERT TEST PASSED")