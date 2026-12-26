"""Extract nightly per-region statistics from NASA Black Marble (VNP46A2) on Google Earth Engine.

All pixel work runs on Google's servers; this script only downloads one small row per
(region, night). Usage (from the project root, with the venv active):

    python -m noor.extract.gee_lights check                 # verify datasets are reachable
    python -m noor.extract.gee_lights build-mask            # one-time: export the web mask asset
    python -m noor.extract.gee_lights meta                  # pixels + population per region
    python -m noor.extract.gee_lights extract --start 2026-02 --end 2026-03
    python -m noor.extract.gee_lights extract               # full period from config.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import ee
except ModuleNotFoundError as exc:
    if exc.name != "ee":
        raise
    ee = None  # Reading the local snapshot does not require Earth Engine.
import pandas as pd

from noor.common import DATA, load_config

# Never use "Gap_Filled_DNB_BRDF_Corrected_NTL": it copies the last good value into
# missing pixels, which would paint over exactly the outages we are trying to see.
RAD = "DNB_BRDF_Corrected_NTL"
VNP_GRID = [15 / 3600, 0, -180, 0, -15 / 3600, 90]       # 15 arc-second Black Marble grid
AOI = [38.0, 28.0, 49.0, 37.6]                            # Iraq + reference cities (lon/lat)
RAW_DIR = DATA / "raw" / "lights"


# --------------------------------------------------------------------------- setup
def init() -> dict:
    if ee is None:
        raise SystemExit("Install earthengine-api before running an extraction.")
    cfg = load_config()
    project = cfg["gee"]["project"]
    if project.startswith("REPLACE"):
        raise SystemExit("Set gee.project in config.yaml (or env NOOR_GEE_PROJECT) first.")
    ee.Initialize(project=project)
    return cfg


def asset_folder(cfg: dict) -> str:
    return f"projects/{cfg['gee']['project']}/assets/noor"


def mask_asset_id(cfg: dict) -> str:
    return f"{asset_folder(cfg)}/web_mask"


def ensure_folder(cfg: dict) -> None:
    """A brand-new Cloud project has no asset folder; create ours once."""
    try:
        ee.data.getAsset(asset_folder(cfg))
    except ee.EEException:
        ee.data.createFolder(asset_folder(cfg))


def regions_fc(cfg: dict) -> ee.FeatureCollection:
    """18 governorates (geoBoundaries) + reference-city discs, each tagged with region_id."""
    gj = json.loads((DATA / "boundaries" / "irq_adm1.geojson").read_text(encoding="utf-8"))
    feats = []
    for f in gj["features"]:
        rid = f["properties"]["shapeISO"]
        feats.append(ee.Feature(ee.Geometry(f["geometry"], None, False), {"region_id": rid}))
    for rid, r in cfg["reference_cities"].items():
        geom = ee.Geometry.Point([r["lon"], r["lat"]]).buffer(r["radius_km"] * 1000)
        feats.append(ee.Feature(geom, {"region_id": rid}))
    return ee.FeatureCollection(feats)


# --------------------------------------------------------------------------- pixel QC
def clear_mask(img: ee.Image) -> ee.Image:
    """1 where the pixel is cloud-free, cirrus-free and snow-free."""
    qc = img.select("QF_Cloud_Mask")
    cloud = qc.rightShift(6).bitwiseAnd(3)          # 0 confident clear, 1 probably clear
    cirrus = qc.rightShift(9).bitwiseAnd(1)
    snow_bit = qc.rightShift(10).bitwiseAnd(1)
    snow = img.select("Snow_Flag").unmask(0)
    return cloud.lte(1).And(cirrus.eq(0)).And(snow_bit.eq(0)).And(snow.neq(1))


def clean_radiance(img: ee.Image) -> ee.Image:
    """High-quality clear radiance, used ONLY for baselines and masks (never for tonight)."""
    good = clear_mask(img).And(img.select("Mandatory_Quality_Flag").lte(1))
    return img.select(RAD).updateMask(good)


def safe_mean(coll: ee.ImageCollection, bands: list[str]) -> ee.Image:
    """Mean of a possibly-empty collection (an empty one yields fully masked bands)."""
    dummy = ee.Image.constant([0] * len(bands)).rename(bands).updateMask(ee.Image(0)).toFloat()
    return coll.select(bands).map(lambda i: i.toFloat()).merge(ee.ImageCollection([dummy])).mean()


# --------------------------------------------------------------------------- web mask
def build_web_mask(cfg: dict) -> ee.Image:
    """Settlement pixels that are historically lit, minus flares/industry and their glow."""
    m, g = cfg["masks"], cfg["gee"]
    vnp = ee.ImageCollection(g["vnp46a2"])
    proj = ee.Projection("EPSG:4326", VNP_GRID)
    built = ee.Image(g["ghsl_built"]).select("built_surface")
    built_frac = (built.reduceResolution(ee.Reducer.mean(), maxPixels=1024)
                  .reproject(proj).divide(1e4))
    y = m["mask_year"]
    # NOAA/EOG annual composite (same VIIRS sensor, cloud-free, outliers removed): one image,
    # so the mask is cheap enough to compute on the fly inside every request.
    hist = (ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V21").filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            .first().select("median_masked").unmask(0).reproject(proj))
    points = hist.gte(m["point_rad_min"]).And(built_frac.lt(m["point_built_max"]))
    points_buf = points.reproject(proj).focalMax(radius=m["point_buffer_m"], units="meters")
    web = (built_frac.gte(m["built_frac_min"]).And(hist.gte(m["hist_lit_min"]))
           .And(points_buf.Not()))
    return web.unmask(0).rename("web").toByte()


def cmd_build_mask(cfg: dict) -> None:
    ensure_folder(cfg)
    web = build_web_mask(cfg)
    region = ee.Geometry.Rectangle(AOI, None, False)
    task = ee.batch.Export.image.toAsset(
        image=web, description="noor_web_mask", assetId=mask_asset_id(cfg),
        region=region, crs="EPSG:4326", crsTransform=VNP_GRID, maxPixels=1e10)
    task.start()
    print("Export started:", mask_asset_id(cfg))
    while task.active():
        print("  ...", task.status()["state"])
        time.sleep(20)
    print("Final state:", task.status())


# --------------------------------------------------------------------------- nightly stats
def night_stats(img, base, web, regions, cfg):
    h, m = cfg["histogram"], cfg["masks"]
    g = cfg["gee"]
    t = ee.Date(img.get("system:time_start"))
    rad = img.select(RAD)
    valid = rad.mask().gt(0)
    radv = rad.unmask(0)
    clear = clear_mask(img).unmask(0).And(valid).And(web)
    bv = base.unmask(0)
    use = clear.And(bv.gte(m["baseline_min"]))
    qf = img.select("Mandatory_Quality_Flag").unmask(255)
    lunar = img.select("DNB_Lunar_Irradiance").unmask(0)

    sums = ee.Image.cat([
        web.rename("n_web"),
        clear.rename("n_clear"),
        radv.multiply(clear).rename("rad_sum"),
        use.rename("n_use"),
        radv.multiply(use).rename("rad_sum_b"),
        bv.multiply(use).rename("base_sum"),
        qf.eq(2).And(clear).rename("n_outlier"),     # kept as a signal, not filtered out
        lunar.multiply(web).rename("lunar_sum"),
    ]).toFloat()
    logr = (radv.max(0.01).divide(bv.max(0.01)).log().divide(math.log(2))
            .clamp(h["lo"], h["hi"] - 1e-6).updateMask(use).rename("logr"))

    merra = safe_mean(ee.ImageCollection(g["merra2_aer"])
                      .filterDate(t.advance(22, "hour"), t.advance(23, "hour")),
                      ["DUEXTTAU", "TOTEXTTAU"])
    era5 = safe_mean(ee.ImageCollection(g["era5_daily"]).filterDate(t, t.advance(1, "day")),
                     ["temperature_2m_max"])

    scale = 463.3127
    # One pass over the pixels: 8 band sums + the ratio histogram, via a combined reducer.
    names = sums.bandNames()
    reducer = (ee.Reducer.sum().repeat(8).setOutputs(["sums"])
               .combine(ee.Reducer.fixedHistogram(h["lo"], h["hi"], h["n_bins"]).setOutputs(["histogram"]),
                        sharedInputs=False))
    fc = ee.Image.cat([sums, logr.unmask(h["lo"] - 1)]).updateMask(ee.Image(1)).reduceRegions(
        regions, reducer, scale, tileScale=2)
    fc = fc.map(lambda f: f.set(ee.Dictionary.fromLists(names, ee.List(f.get("sums")))))
    fc = ee.Image.cat([merra, era5]).reduceRegions(fc, ee.Reducer.mean(), 10000)
    date = t.format("YYYY-MM-dd")
    return fc.map(lambda f: ee.Feature(None, f.toDictionary()).set("night_id", date))


def monthly_baseline(month_start: ee.Date, cfg: dict) -> ee.Image:
    vnp = ee.ImageCollection(cfg["gee"]["vnp46a2"])
    n = cfg["masks"]["baseline_months"]
    return vnp.filterDate(month_start.advance(-n, "month"), month_start).map(clean_radiance).median()


def _parse(features: list[dict], cfg: dict) -> pd.DataFrame:
    nb = cfg["histogram"]["n_bins"]
    rows = []
    for f in features:
        p = dict(f["properties"])
        hist = p.pop("histogram", None)
        counts = [0.0] * nb
        if hist:
            for i, pair in enumerate(hist[:nb]):
                counts[i] = float(pair[1])
        for i in range(nb):
            p[f"h{i:02d}"] = counts[i]
        rows.append(p)
    df = pd.DataFrame(rows)
    return df.rename(columns={"DUEXTTAU": "dust_aod", "TOTEXTTAU": "total_aod",
                              "temperature_2m_max": "t2m_max"})


def extract_range(start: str, end: str, cfg: dict, web: ee.Image, regions, depth: int = 0):
    """Extract nights in [start, end) that share the baseline of start's month."""
    vnp = ee.ImageCollection(cfg["gee"]["vnp46a2"])
    base = monthly_baseline(ee.Date(start[:7] + "-01"), cfg)
    coll = vnp.filterDate(start, end)
    fc = coll.map(lambda img: night_stats(img, base, web, regions, cfg)).flatten()
    for attempt in range(3):
        try:
            return _parse(fc.getInfo()["features"], cfg)
        except ee.EEException as e:
            msg = str(e)
            if ("timed out" in msg or "memory" in msg.lower()) and depth < 3:
                s, e2 = pd.Timestamp(start), pd.Timestamp(end)
                if (e2 - s).days > 1:
                    mid = (s + (e2 - s) / 2).strftime("%Y-%m-%d")
                    a = extract_range(start, mid, cfg, web, regions, depth + 1)
                    b = extract_range(mid, end, cfg, web, regions, depth + 1)
                    return pd.concat([a, b], ignore_index=True)
            print(f"  retry {attempt + 1} for {start}: {msg[:120]}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed {start}..{end}")


def web_image(cfg: dict) -> ee.Image:
    """Exported mask asset if it exists, otherwise the same mask computed on the fly."""
    try:
        ee.data.getAsset(mask_asset_id(cfg))
        return ee.Image(mask_asset_id(cfg)).select(0).rename("web")
    except ee.EEException:
        return build_web_mask(cfg)


def cmd_extract(cfg: dict, start: str, end: str, workers: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    web = web_image(cfg)
    regions = regions_fc(cfg)
    months = pd.period_range(start, end, freq="M")
    todo = [m for m in months if not (RAW_DIR / f"{m}.csv").exists()]
    print(f"{len(months)} months in range, {len(todo)} to download")

    def job(m):
        s = m.start_time.strftime("%Y-%m-%d")
        e = (m.end_time + pd.Timedelta(seconds=1)).strftime("%Y-%m-%d")
        e = min(e, (pd.Timestamp(cfg["period"]["end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        df = extract_range(s, e, cfg, web, regions)
        df.to_csv(RAW_DIR / f"{m}.csv", index=False)
        return m, len(df)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, m) for m in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                m, n = fut.result()
                print(f"[{i}/{len(todo)}] {m}: {n} rows")
            except Exception as exc:                                   # keep going
                print(f"[{i}/{len(todo)}] FAILED: {exc}")


EXPORT_FOLDER = "noor_exports"
EXPORT_COLUMNS = ["region_id", "night_id", "n_web", "n_clear", "rad_sum", "n_use", "rad_sum_b",
                  "base_sum", "n_outlier", "lunar_sum", "histogram", "DUEXTTAU", "TOTEXTTAU",
                  "temperature_2m_max"]


def year_collection(year: int, cfg: dict, web: ee.Image, regions) -> ee.FeatureCollection:
    """All nights of one year; each month uses its own pixel baseline."""
    vnp = ee.ImageCollection(cfg["gee"]["vnp46a2"])
    first = max(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(cfg["period"]["start"]))
    last = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(cfg["period"]["end"]))
    parts = []
    for m in pd.period_range(first, last, freq="M"):
        start = ee.Date(m.start_time.strftime("%Y-%m-%d"))
        base = monthly_baseline(start, cfg)
        coll = vnp.filterDate(start, start.advance(1, "month"))
        parts.append(coll.map(lambda img, b=base: night_stats(img, b, web, regions, cfg)).flatten())
    return ee.FeatureCollection(parts).flatten()


def cmd_export(cfg: dict, start: str, end: str) -> None:
    """Start one server-side batch export per year (results land in Google Drive)."""
    web, regions = web_image(cfg), regions_fc(cfg)
    for year in range(int(start[:4]), int(end[:4]) + 1):
        fc = year_collection(year, cfg, web, regions)
        task = ee.batch.Export.table.toDrive(
            collection=fc, description=f"noor_{year}", folder=EXPORT_FOLDER,
            fileNamePrefix=f"noor_{year}", fileFormat="CSV", selectors=EXPORT_COLUMNS)
        task.start()
        print(f"started export {year}: {task.id}")


def cmd_status() -> None:
    for t in ee.batch.Task.list()[:30]:
        s = t.status()
        if s["description"].startswith("noor_"):
            print(f"{s['description']:12s} {s['state']:10s} {s.get('error_message', '')}")


def parse_export_csv(path) -> pd.DataFrame:
    """Earth Engine writes the histogram as a JSON array string; expand it to h00..hNN."""
    cfg = load_config()
    nb = cfg["histogram"]["n_bins"]
    df = pd.read_csv(path)
    counts = []
    for h in df["histogram"].fillna(""):
        c = [0.0] * nb
        if isinstance(h, str) and h.startswith("["):
            for i, pair in enumerate(json.loads(h)[:nb]):
                c[i] = float(pair[1])
        counts.append(c)
    hist = pd.DataFrame(counts, columns=[f"h{i:02d}" for i in range(nb)], index=df.index)
    df = pd.concat([df.drop(columns="histogram"), hist], axis=1)
    return df.rename(columns={"DUEXTTAU": "dust_aod", "TOTEXTTAU": "total_aod",
                              "temperature_2m_max": "t2m_max"})


def cmd_download() -> None:
    """Fetch finished yearly CSVs from Google Drive into data/raw/lights/."""
    import io
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    drive = build("drive", "v3", credentials=ee.data.get_persistent_credentials(),
                  cache_discovery=False)
    q = "name contains 'noor_' and name contains '.csv' and trashed = false"
    files = drive.files().list(q=q, fields="files(id,name,size,modifiedTime)",
                               orderBy="modifiedTime desc", pageSize=100).execute()["files"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    seen = set()
    for f in files:
        if f["name"] in seen:                       # newest copy wins
            continue
        seen.add(f["name"])
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, drive.files().get_media(fileId=f["id"]))
        done = False
        while not done:
            _, done = dl.next_chunk()
        tmp = RAW_DIR / ("_" + f["name"])
        tmp.write_bytes(buf.getvalue())
        df = parse_export_csv(tmp)
        tmp.unlink()
        out = RAW_DIR / f["name"].replace("noor_", "")
        df.to_csv(out, index=False)
        print(f"{f['name']}: {len(df)} rows -> {out.name}")


def cmd_meta(cfg: dict) -> None:
    """Static per-region info: number of web pixels and total population."""
    web = web_image(cfg).rename("n_web_static")
    pop = ee.Image(cfg["gee"]["ghsl_pop"]).select("population_count").rename("population")
    regions = regions_fc(cfg)
    fc = web.reduceRegions(regions, ee.Reducer.sum().setOutputs(["n_web_static"]), 463.3127)
    fc = pop.reduceRegions(fc, ee.Reducer.sum().setOutputs(["population"]), 100, tileScale=4)
    rows = [f["properties"] for f in fc.getInfo()["features"]]
    out = pd.DataFrame(rows)[["region_id", "n_web_static", "population"]]
    out.to_csv(DATA / "raw" / "regions_meta.csv", index=False)
    print(out.to_string(index=False))


def cmd_check(cfg: dict) -> None:
    g = cfg["gee"]
    for key in ["vnp46a2", "merra2_aer", "era5_daily"]:
        c = ee.ImageCollection(g[key])
        first = ee.Date(c.first().get("system:time_start")).format("YYYY-MM-dd").getInfo()
        last = ee.Date(c.sort("system:time_start", False).first().get("system:time_start")) \
            .format("YYYY-MM-dd HH:mm").getInfo()
        bands = c.first().bandNames().getInfo()
        print(f"{key:12s} {first} -> {last}  bands: {bands[:8]}")
    for key in ["ghsl_built", "ghsl_pop"]:
        print(f"{key:12s} bands: {ee.Image(g[key]).bandNames().getInfo()}")
    try:
        ee.data.getAsset(mask_asset_id(cfg))
        print("web mask asset: OK")
    except Exception:
        print("web mask asset: missing -> run build-mask")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "build-mask", "meta", "extract",
                                        "export", "status", "download"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    cfg = init()
    if args.command == "check":
        cmd_check(cfg)
    elif args.command == "export":
        cmd_export(cfg, args.start or cfg["period"]["start"], args.end or cfg["period"]["end"])
    elif args.command == "status":
        cmd_status()
    elif args.command == "download":
        cmd_download()
    elif args.command == "build-mask":
        cmd_build_mask(cfg)
    elif args.command == "meta":
        cmd_meta(cfg)
    else:
        cmd_extract(cfg, args.start or cfg["period"]["start"][:7],
                    args.end or cfg["period"]["end"][:7], args.workers or cfg["gee"]["workers"])


if __name__ == "__main__":
    main()
