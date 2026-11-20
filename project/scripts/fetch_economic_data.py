#!/usr/bin/env python3
"""Fetch public official macroeconomic inputs; store raw bytes and provenance."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset/economic_2026-11-02/raw"
SOURCES = {
    "eurostat_gdp.json": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/namq_10_gdp?lang=EN&freq=Q&s_adj=SCA&unit=CLV_I20&na_item=B1GQ&sinceTimePeriod=2010-Q1",
    "ecb_rtd_gdp_history.csv": "https://data-api.ecb.europa.eu/service/data/RTD/Q.S0.S.G_GDPM_TO_C.E?startPeriod=2010-Q1&includeHistory=true&format=csvdata",
    "ecb_rtd_esi_history.csv": "https://data-api.ecb.europa.eu/service/data/RTD/M.S0.S.Y_ESIND.F?startPeriod=2010-01&includeHistory=true&format=csvdata",
    "ecb_eurusd_history.csv": "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?startPeriod=2010-01-01&endPeriod=2026-03-31&includeHistory=true&format=csvdata",
    "eia_brent.xls": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls",
}


def fetch(item):
    name, url = item
    path = OUT / name
    try:
        if path.exists():
            data = path.read_bytes()
            return {"name": name, "url": url, "status": "reused", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        request = urllib.request.Request(url, headers={"User-Agent": "AirportTrafficResearch/1.0", "Accept": "application/vnd.sdmx.data+csv;version=1.0, application/json, text/csv, */*"})
        with urllib.request.urlopen(request, timeout=40) as response:
            data = response.read()
            headers = {key: response.headers.get(key) for key in ("Content-Type", "Last-Modified", "ETag")}
        if not data:
            raise ValueError("Empty response")
        path.write_bytes(data)
        print(name, len(data), flush=True)
        return {"name": name, "url": url, "status": "downloaded", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "headers": headers}
    except Exception as exc:
        print(name, type(exc).__name__, str(exc), flush=True)
        return {"name": name, "url": url, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, SOURCES.items()))
    (OUT.parent / "download_manifest.json").write_text(json.dumps({"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "sources": records}, ensure_ascii=False, indent=2))
