"""Reconstruct recorded macroeconomic vintages without future revisions."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

COUNTRY_CODES = {
    "Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Czechia": "CZ",
    "Denmark": "DK", "Finland": "FI", "France": "FR", "Georgia": "GE", "Germany": "DE",
    "Greece": "EL", "Hungary": "HU", "Italy": "IT", "Latvia": "LV", "Luxembourg": "LU",
    "Malta": "MT", "Netherlands": "NL", "Norway": "NO", "Poland": "PL", "Portugal": "PT",
    "Romania": "RO", "Serbia": "RS", "Spain": "ES", "Sweden": "SE", "Switzerland": "CH",
    "Türkiye": "TR", "United Kingdom of Great Britain and Northern Ireland": "UK",
}


class RecordedVintages:
    def __init__(self, path, frequency):
        d = pd.read_csv(path)
        replace = d.ACTION.eq("Replace")
        timestamp = d.VALID_FROM.where(replace, d.VALID_TO)
        d["event"] = pd.to_datetime(timestamp, utc=True, format="mixed")
        d["period"] = pd.PeriodIndex(d.TIME_PERIOD, freq=frequency)
        d["value"] = pd.to_numeric(d.OBS_VALUE, errors="coerce")
        d.loc[~replace, "value"] = np.nan
        d["priority"] = replace.astype(int)
        self.events = d.sort_values(["event", "priority"])
        self.frequency = frequency

    def snapshot(self, origin, buffer_days=14):
        cutoff = pd.Timestamp(origin, tz="UTC") - pd.Timedelta(days=buffer_days)
        effective = cutoff
        while True:
            events = self.events[self.events.event.le(effective)]
            d = events.drop_duplicates("period", keep="last")
            d = d[d["value"].notna()]
            if len(d):
                break
            if events.empty:
                raise ValueError(f"No recorded vintage available by {cutoff}")
            # A database withdrawal is not a license to use a future revision.
            # Retain the last nonempty earlier snapshot, explicitly marked stale.
            effective = events.event.max() - pd.Timedelta(nanoseconds=1)
        d = d[d.period.map(lambda p: p.end_time.tz_localize("UTC")).le(cutoff)]
        d = d.set_index("period").sort_index()
        d.attrs["effective_snapshot_cutoff"] = effective.isoformat()
        d.attrs["prior_snapshot_after_withdrawal"] = effective < cutoff
        return d, cutoff

    def features(self, origin, buffer_days=14):
        d, cutoff = self.snapshot(origin, buffer_days)
        if self.frequency == "Q":
            eligible = [p for p in d.index if p - 1 in d.index and p - 4 in d.index]
            if not eligible:
                raise ValueError(f"GDP vintage lacks lagged reference periods at {origin}")
            p = max(eligible)
            rows = d.loc[[p, p - 1, p - 4]]
            y, q, a = rows["value"].to_numpy()
            values = np.array([100 * (y / a - 1), 100 * (y / q - 1), (pd.Timestamp(origin) - p.end_time).days / 365])
        else:
            eligible = [p for p in d.index if p - 3 in d.index]
            if not eligible:
                raise ValueError(f"ESI vintage lacks lagged reference periods at {origin}")
            p = max(eligible)
            rows = d.loc[[p, p - 3]]
            y, old = rows["value"].to_numpy()
            values = np.array([(y - 100) / 10, (y - old) / 10, (pd.Timestamp(origin) - p.end_time).days / 90])
        used = rows.event.max()
        if used > cutoff or p.end_time >= pd.Timestamp(origin):
            raise AssertionError("Economic feature used future data")
        audit = {"origin": str(pd.Timestamp(origin).date()), "buffer_days": buffer_days,
            "cutoff": cutoff.isoformat(), "latest_period": str(p), "latest_used_event": used.isoformat(),
            "effective_snapshot_cutoff": d.attrs["effective_snapshot_cutoff"],
            "prior_snapshot_after_withdrawal": bool(d.attrs["prior_snapshot_after_withdrawal"])}
        return values, audit


class EconomicInputs:
    def __init__(self, directory):
        self.directory = Path(directory)
        raw = self.directory / "raw"
        self.gdp = RecordedVintages(raw / "ecb_rtd_gdp_history.csv", "Q")
        self.esi = RecordedVintages(raw / "ecb_rtd_esi_history.csv", "M")
        j = json.loads((raw / "eurostat_gdp.json").read_text())
        geo = j["dimension"]["geo"]["category"]["index"]
        times = j["dimension"]["time"]["category"]["index"]
        n_time = len(times)
        self.national = {}
        for country, position in geo.items():
            self.national[country] = pd.Series({pd.Period(p, freq="Q"): j["value"].get(str(position * n_time + t), np.nan)
                                                for p, t in times.items()}).dropna().sort_index()
        # Market quotes are current-history downloads, not reconstructed vintages.
        fx = pd.read_csv(raw / "ecb_eurusd_history.csv")
        self.fx = pd.Series(pd.to_numeric(fx.OBS_VALUE, errors="coerce").to_numpy(), index=pd.to_datetime(fx.TIME_PERIOD)).dropna().sort_index()
        sys.path.insert(0, "/tmp/airport-econ-deps")
        oil = pd.read_excel(raw / "eia_brent.xls", sheet_name="Data 1", skiprows=2, engine="xlrd")
        self.oil = pd.Series(pd.to_numeric(oil.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(oil.iloc[:, 0])).dropna().sort_index()

    def national_features(self, origin, countries, lag_days=120):
        cutoff = pd.Timestamp(origin) - pd.Timedelta(days=lag_days)
        output, coverage = [], []
        for country in countries:
            series = self.national.get(COUNTRY_CODES[country], pd.Series(dtype=float))
            available = series[[p.end_time <= cutoff for p in series.index]]
            eligible = [p for p in available.index if p - 1 in available.index and p - 4 in available.index]
            if not eligible:
                output.append([0., 0., 0., 1.])
                coverage.append(False)
                continue
            p = max(eligible)
            values = available.loc[[p, p - 1, p - 4]].to_numpy()
            stale = (pd.Timestamp(origin) - p.end_time).days > 370
            if stale:
                output.append([0., 0., 0., 1.])
                coverage.append(False)
            else:
                y, q, a = values
                output.append([100 * (y / a - 1), 100 * (y / q - 1), (pd.Timestamp(origin) - p.end_time).days / 365, 0.])
                coverage.append(True)
        return np.asarray(output), coverage

    def market_features(self, origin):
        cutoff = pd.Timestamp(origin) - pd.Timedelta(days=7)
        values = []
        for series in (self.oil, self.fx):
            now = series.loc[:cutoff].iloc[-1]
            before = series.loc[:cutoff - pd.Timedelta(days=30)].iloc[-1]
            values.extend([np.log(now), np.log(now / before)])
        return np.asarray(values)

    def regional_features(self, origins, buffer_days=14):
        gdp, esi, audit = [], [], []
        for origin in origins:
            g, ga = self.gdp.features(origin, buffer_days)
            e, ea = self.esi.features(origin, buffer_days)
            gdp.append(g); esi.append(e)
            audit.append({"gdp": ga, "esi": ea})
        return np.asarray(gdp), np.asarray(esi), audit
