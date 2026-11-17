import io, gzip, time, sys, concurrent.futures as cf
import pandas as pd, requests
B = "https://cdn.gea.esac.esa.int/Gaia/gdr3/Variability"
T = [("ms", "vari_ms_oscillator", "frequency1"), ("rot", "vari_rotation_modulation", "best_rotation_period"),
     ("lpv", "vari_long_period_variable", "frequency"), ("st", "vari_short_timescale", "frequency"), ("eb", "vari_eclipsing_binary", "frequency")]
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (catalogue-audit)"
def get(url, tries=6):
    for a in range(tries):
        try:
            r = S.get(url, timeout=120); r.raise_for_status(); return r.content
        except Exception as e:
            time.sleep(3 + 5 * a)
    raise RuntimeError("failed " + url)
def one(tab, col, f):
    d = pd.read_csv(io.BytesIO(gzip.decompress(get(f"{B}/{tab}/{f}"))), comment="#", usecols=["source_id", col])
    return d[d[col].notna()]
for name, tab, col in T:
    t0 = time.time()
    files = [l.split()[1] for l in get(f"{B}/{tab}/_MD5SUM.txt").decode().splitlines() if l.strip().endswith(".csv.gz")]
    with cf.ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(lambda f: one(tab, col, f), files))
    df = pd.concat(parts, ignore_index=True).rename(columns={col: "val"}); df.to_parquet(f"gaia_{name}.parquet")
    print(name, len(files), "files,", len(df), "rows with a period,", round(time.time() - t0), "s", flush=True)
print("STATIC DOWNLOAD DONE", flush=True)
