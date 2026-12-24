"""Live prediction must keep working when Open-Meteo refuses the server and when NASA has no recent cloud data."""
import json, os, sys, urllib.error
from datetime import date, timedelta
import joblib, numpy as np, pandas as pd, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import live

TODAY = date(2026, 12, 24)
RISK = ["Normal", "Elevated", "Extreme"]


@pytest.fixture(scope="module")
def models():
    p = lambda *a: os.path.join(ROOT, *a)
    features = json.load(open(p("models/metadata.json")))["features"]
    history = pd.read_csv(p("data/processed/climatepred_features.csv"), parse_dates=["date"])
    return (joblib.load(p("models/xgb_tmax_next_day.joblib")), joblib.load(p("models/heat_risk_classifier.joblib")),
            features, live.fit_cloud_model(history))


@pytest.fixture(autouse=True)
def clean_cache():
    live.clear_cache()


def open_meteo(lat=13.08, lon=80.27, last=TODAY + timedelta(days=2), days=48):
    ds = [last - timedelta(days=i) for i in range(days)][::-1]
    hours = [f"{d}T{h:02d}:00" for d in ds for h in range(24)]
    return {"latitude": lat, "longitude": lon,
            "daily": {"time": [str(d) for d in ds], "temperature_2m_max": [30.0 + (i % 3) for i in range(days)],
                      "temperature_2m_min": [23.0] * days, "temperature_2m_mean": [26.0] * days, "precipitation_sum": [0.0] * days},
            "hourly": {"time": hours, "relative_humidity_2m": [75.0] * len(hours), "wind_speed_10m": [12.0] * len(hours),
                       "cloud_cover": [40.0] * len(hours), "surface_pressure": [1008.0] * len(hours),
                       "shortwave_radiation": [200.0] * len(hours)}}


def nasa():
    """Shape seen on 2026-12-24: no cloud at all, solar 5 days behind, weather 3 days behind."""
    ds = [TODAY - timedelta(days=i) for i in range(71)][::-1]
    val = {"T2M": 25.1, "T2M_MAX": 29.6, "T2M_MIN": 21.5, "RH2M": 74.5, "PRECTOTCORR": 0.0, "WS2M": 1.5, "ALLSKY_SFC_SW_DWN": 14.8, "PS": 100.8}
    p = {k: {f"{d:%Y%m%d}": (v if d <= TODAY - timedelta(days=5 if k.startswith("ALLSKY") else 3) else -999.0) for d in ds} for k, v in val.items()}
    p["CLOUD_AMT"] = {f"{d:%Y%m%d}": -999.0 for d in ds}
    return {"properties": {"parameter": p}}


def refuse(*a, **k):
    raise urllib.error.HTTPError("https://api.open-meteo.com", 429, "Too Many Requests", {}, None)


def predict(models, city="Chennai", **k):
    reg, clf, features, cloud = models
    return live.live_predict(city, reg, clf, features, RISK, cloud_model=cloud, today=TODAY, **k)


def test_open_meteo_refuses_server_and_nasa_has_no_cloud(models, monkeypatch):
    monkeypatch.setattr(live, "fetch_open_meteo", refuse)
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: nasa())
    r = predict(models)
    assert r["latest_observation_day"] == "2026-12-19" and r["prediction_for"] == "2026-12-20"
    assert 24 < r["predicted_tmax"] < 36
    assert r["cloud_estimated"] and 0 <= r["today_inputs"]["CLOUD_AMT"] <= 100
    assert "NASA" in r["source"] and r["days_behind"] == 4


def test_browser_data_is_used_without_any_server_request(models, monkeypatch):
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: pytest.fail("server request made"))
    r = predict(models, browser_json=json.dumps(open_meteo()))
    assert r["latest_observation_day"] == "2026-12-23" and r["prediction_for"] == "2026-12-24"
    assert r["open_meteo_value_for_that_day"] is not None and not r["cloud_estimated"] and r["days_behind"] == 0


@pytest.mark.parametrize("bad", ["", "null", "not json", "[]", '{"error": true, "reason": "limit"}',
                                 json.dumps(open_meteo(lat=28.6, lon=77.2)),            # another place
                                 json.dumps({**open_meteo(), "daily": {}}), "x" * 2_000_001])
def test_bad_browser_data_falls_back_to_the_server(models, monkeypatch, bad):
    calls = []
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: calls.append(1) or open_meteo())
    assert predict(models, browser_json=bad)["latest_observation_day"] == "2026-12-23"
    assert calls == [1]


def test_browser_data_with_impossible_values_is_rejected(models, monkeypatch):
    js = open_meteo(); js["daily"]["temperature_2m_max"][-4] = 900
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: open_meteo())
    assert predict(models, browser_json=json.dumps(js))["today_inputs"]["T2M_MAX"] < 60


def test_server_answer_is_reused_but_browser_data_is_never_shared(models, monkeypatch):
    calls = []
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: calls.append(1) or open_meteo())
    predict(models, browser_json=json.dumps(open_meteo()))
    assert calls == []
    predict(models); predict(models)
    assert calls == [1]


def test_gap_in_days_is_not_bridged(models, monkeypatch):
    js = nasa()
    for k in js["properties"]["parameter"]:
        js["properties"]["parameter"][k]["20261210"] = -999.0
    monkeypatch.setattr(live, "fetch_open_meteo", refuse)
    monkeypatch.setattr(live, "_get_json", lambda *a, **k: js)
    # only 9 unbroken days after the gap; 7-day lags and 30-day means across it would be wrong
    with pytest.raises(RuntimeError, match="days in a row"):
        predict(models)


def test_cloud_estimate_follows_real_cloud(models):
    h = pd.read_csv(os.path.join(ROOT, "data/processed/climatepred_features.csv"), parse_dates=["date"])
    h = h[h.date >= "2024-03-20"].dropna(subset=["CLOUD_AMT"])
    est = live.estimate_cloud(models[3], h)
    assert np.corrcoef(est, h.CLOUD_AMT)[0, 1] > 0.75


def test_default_today_is_indian_date():
    assert live.today_ist() == pd.Timestamp.now(tz="Asia/Kolkata").date()
