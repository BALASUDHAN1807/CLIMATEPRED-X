"""Live prediction: fetch recent real observations from Open-Meteo, build the training-time features, predict next-day Tmax.

Open-Meteo (https://open-meteo.com/) is free, needs no key, and serves ERA5/ICON-based hourly + daily data with ~1 h latency.
The page asks the visitor's own browser to fetch it first, because Open-Meteo limits requests per IP address and a free
host shares its address with many other apps. If the browser cannot, the server tries, and NASA POWER is the last backup.
Units are converted to match the NASA POWER training data:
  wind 10 m km/h -> 2 m m/s  (÷3.6, ×0.75 log-profile factor)   pressure hPa -> kPa   radiation W/m² hourly -> MJ/m²/day
"""
import json, time, urllib.request, urllib.parse, logging
log = logging.getLogger("climatepred.live")
from datetime import date, timedelta
import numpy as np, pandas as pd

CITIES = {"Chennai": (13.08, 80.27), "Coimbatore": (11.02, 76.96), "Madurai": (9.93, 78.12),
          "Tiruchirappalli": (10.79, 78.70), "Salem": (11.66, 78.15), "Tirunelveli": (8.71, 77.76)}

WEATHER = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT", "PS"]
CLOUD_INPUTS = ["ALLSKY_SFC_SW_DWN", "RH2M", "diurnal_range", "doy_sin", "doy_cos", "lat", "lon"]
MIN_DAYS = 31
MAX_BROWSER_BYTES = 2_000_000
CACHE_SECONDS = 3600
_cache = {}

def today_ist():
    """The cities are in India; the server clock is UTC."""
    return pd.Timestamp.now(tz="Asia/Kolkata").date()

def clear_cache():
    _cache.clear()

def open_meteo_url(lat, lon, past_days=45):
    return "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "timezone": "Asia/Kolkata", "past_days": past_days, "forecast_days": 3,
        "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum",
        "hourly": "relative_humidity_2m,wind_speed_10m,cloud_cover,surface_pressure,shortwave_radiation",
    })

def _get_json(url, timeout):
    log.info("live fetch: %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "CLIMATEPRED-AI/1.0 (student project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def fetch_open_meteo(lat, lon, timeout=20):
    """Server-side fetch. A good answer is reused for an hour, since the data itself is only updated hourly."""
    hit = _cache.get((lat, lon))
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    js = _get_json(open_meteo_url(lat, lon), timeout)
    if js.get("error"):
        raise RuntimeError(f"Open-Meteo error: {js.get('reason')}")
    _cache[(lat, lon)] = (time.time(), js)
    return js

def fit_cloud_model(history):
    """Least-squares estimate of cloud amount from sunshine, humidity, daily temperature range, season and place.

    NASA POWER publishes recent sunshine but not recent cloud, and the trained model needs both. Fitted on the training
    period only (before 2022-08-09), so checks on later dates are fair.
    """
    h = history[history.date < "2022-08-09"].dropna(subset=CLOUD_INPUTS + ["CLOUD_AMT"])
    A = np.column_stack([np.ones(len(h)), h[CLOUD_INPUTS].to_numpy(float)])
    return np.linalg.lstsq(A, h.CLOUD_AMT.to_numpy(float), rcond=None)[0]

def estimate_cloud(coef, d):
    return np.clip(np.column_stack([np.ones(len(d)), d[CLOUD_INPUTS].to_numpy(float)]) @ coef, 0, 100)

def fetch_nasa_power_recent(city, cloud_model=None, days=70, timeout=40):
    """Backup: NASA POWER daily API (same product as training). Lags real time by a few days."""
    lat, lon = CITIES[city]
    end = today_ist(); start = end - timedelta(days=days)
    js = _get_json("https://power.larc.nasa.gov/api/temporal/daily/point?" + urllib.parse.urlencode({
        "parameters": ",".join(WEATHER), "community": "AG", "longitude": lon, "latitude": lat,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"}), timeout)
    df = pd.DataFrame(js["properties"]["parameter"]).astype(float).replace(-999, np.nan)
    df.insert(0, "date", pd.to_datetime(df.index, format="%Y%m%d"))
    df = df.reset_index(drop=True)
    df["city"], df["lat"], df["lon"], df["complete"] = city, lat, lon, True
    df["cloud_estimated"] = False
    if cloud_model is not None:
        f = _season(df)
        gap = df.CLOUD_AMT.isna() & f[CLOUD_INPUTS].notna().all(axis=1)
        if gap.any():
            df.loc[gap, "CLOUD_AMT"] = estimate_cloud(cloud_model, f[gap])
            df.loc[gap, "cloud_estimated"] = True
    return df

def parse_browser_json(text, city):
    """Read the Open-Meteo answer the visitor's browser sent. It is untrusted: used for that visitor only, never cached."""
    if not text or len(text) > MAX_BROWSER_BYTES:
        return None
    try:
        js = json.loads(text)
        lat, lon = CITIES[city]
        if abs(js["latitude"] - lat) > 0.3 or abs(js["longitude"] - lon) > 0.3:
            raise ValueError("data is for another place")
        daily = to_daily_frame(js, city)
        seen = daily[["T2M", "T2M_MAX", "T2M_MIN"]].stack()
        if daily.empty or not seen.between(-20, 60).all():
            raise ValueError("temperatures out of range")
        return daily
    except Exception as e:
        log.warning("browser data ignored: %s: %s", type(e).__name__, e)
        return None

def unbroken_days(daily, today):
    """The latest run of complete past days with no gap; lags and rolling means are wrong across a gap."""
    obs = daily[(daily.date.dt.date < today) & daily.complete].dropna(subset=WEATHER).sort_values("date")
    run = (obs.date.diff() != pd.Timedelta(days=1)).cumsum()
    return obs[run == run.iloc[-1]] if len(obs) else obs

def to_daily_frame(js, city):
    """Convert an Open-Meteo response to the NASA-POWER-style daily table used in training."""
    d = pd.DataFrame(js["daily"]); d["date"] = pd.to_datetime(d["time"])
    h = pd.DataFrame(js["hourly"]); h["date"] = pd.to_datetime(h["time"]).dt.normalize()
    hd = h.groupby("date").agg(RH2M=("relative_humidity_2m", "mean"), WS10=("wind_speed_10m", "mean"),
                               CLOUD_AMT=("cloud_cover", "mean"), PS=("surface_pressure", "mean"),
                               SW=("shortwave_radiation", "sum"), n=("relative_humidity_2m", "count")).reset_index()
    out = d.merge(hd, on="date", how="left")
    out = out.rename(columns={"temperature_2m_max": "T2M_MAX", "temperature_2m_min": "T2M_MIN",
                              "temperature_2m_mean": "T2M", "precipitation_sum": "PRECTOTCORR"})
    out["WS2M"] = out["WS10"] / 3.6 * 0.75
    out["PS"] = out["PS"] / 10.0
    out["ALLSKY_SFC_SW_DWN"] = out["SW"] * 3600 / 1e6
    out["city"] = city; out["lat"], out["lon"] = CITIES[city]
    out["complete"] = out["n"] >= 24
    out["cloud_estimated"] = False
    cols = ["date", "city", "lat", "lon", "T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT", "PS", "complete", "cloud_estimated"]
    return out[cols]

def _season(d):
    d = d.copy()
    d["diurnal_range"] = d["T2M_MAX"] - d["T2M_MIN"]
    doy = d.date.dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return d

def build_features(daily):
    """Identical feature recipe to the training pipeline (make_features), for a single city."""
    d = _season(daily.sort_values("date"))
    for lag in [1, 2, 3, 7]:
        d[f"tmax_lag{lag}"] = d["T2M_MAX"].shift(lag)
    d["tmax_roll7"] = d["T2M_MAX"].rolling(7).mean()
    d["tmax_roll30"] = d["T2M_MAX"].rolling(30).mean()
    d["tmax_std7"] = d["T2M_MAX"].rolling(7).std()
    d["tmin_lag1"] = d["T2M_MIN"].shift(1)
    d["rain_roll3"] = d["PRECTOTCORR"].rolling(3).sum()
    d["month"] = d.date.dt.month
    return d

def live_predict(city, reg, clf, features, risk_names, explainer=None, today=None, browser_json=None, cloud_model=None):
    """Returns dict with the prediction for the day after the latest complete observation day, plus Open-Meteo's forecast."""
    today = today or today_ist()
    provider, source = "Open-Meteo", "Open-Meteo forecast API (ERA5/ICON), timezone Asia/Kolkata"
    daily = parse_browser_json(browser_json, city)
    if daily is None or len(unbroken_days(daily, today)) < MIN_DAYS:
        try:
            daily = to_daily_frame(fetch_open_meteo(*CITIES[city]), city)
        except Exception as e:
            log.warning("Open-Meteo failed on the server: %s: %s", type(e).__name__, e)
            daily = fetch_nasa_power_recent(city, cloud_model)
            provider, source = "NASA POWER", "NASA POWER daily API (backup, because Open-Meteo did not answer)"
    obs = unbroken_days(daily, today)
    if len(obs) < MIN_DAYS:
        raise RuntimeError(f"{provider} gave only {len(obs)} complete days in a row; {MIN_DAYS} are needed for the 30-day average.")
    feats = build_features(obs).dropna(subset=features)
    row = feats.iloc[-1]
    X = row[features].to_frame().T.astype(float)
    t = float(reg.predict(X)[0]); risk = risk_names[int(clf.predict(X)[0])]
    target_day = (row.date + pd.Timedelta(days=1)).date()
    om = daily[daily.date.dt.date == target_day]
    om_tmax = float(om.T2M_MAX.iloc[0]) if len(om) and pd.notna(om.T2M_MAX.iloc[0]) else None
    drivers = None
    if explainer is not None:
        sv = pd.Series(explainer.shap_values(X)[0], index=features).sort_values(key=np.abs, ascending=False).head(6)
        drivers = sv.round(2).to_dict()
    return {"city": city, "latest_observation_day": str(row.date.date()), "prediction_for": str(target_day),
            "predicted_tmax": round(t, 1), "heat_risk": risk, "open_meteo_value_for_that_day": om_tmax,
            "today_inputs": {k: round(float(row[k]), 2) for k in ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT", "PS"]},
            "drivers": drivers, "recent": obs[["date", "T2M_MAX"]].tail(30), "fetched_days": int(len(obs)),
            "source": source, "provider": provider, "cloud_estimated": bool(row.cloud_estimated),
            "days_behind": (today - target_day).days}
