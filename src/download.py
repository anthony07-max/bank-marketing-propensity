"""Download the UCI Bank Marketing dataset (Moro, Cortez & Rita, 2014; CC BY 4.0)."""
import io, zipfile
from pathlib import Path
import requests

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "bank-additional-full.csv"
    if out.exists():
        print(f"Already downloaded: {out}")
        return
    print(f"Downloading {URL}")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    outer = zipfile.ZipFile(io.BytesIO(r.content))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    out.write_bytes(inner.read("bank-additional/bank-additional-full.csv"))
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
