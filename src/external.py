"""Rebuild Table 4 from GEO source matrices, platform annotation and the publication supplement."""

import csv
import gzip
import re
import tarfile
import hashlib
import collections
import shutil
from urllib.request import urlopen
import numpy as np
import openpyxl
import pandas as pd
from analysis import d_external, obj, WEIGHTS, PT, PN
from check_results import bootstrap, rows, compare
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

ALIASES = {
    "PPAP2A": "PLPP1",
    "NKX3.1": "NKX3-1",
    "NKX3A": "NKX3-1",
    "NKX2.1": "NKX2-1",
    "TITF1": "NKX2-1",
}


def norm_id(x):
    return re.sub("[^A-Z0-9]", "", x.strip().upper())


def gg_pair(primary, secondary):
    if primary not in (3, 4, 5) or secondary not in (3, 4, 5):
        return -1
    if primary + secondary >= 8:
        return 3
    return {(3, 3): 0, (3, 4): 1, (4, 3): 2}[(primary, secondary)]


def parse_grade(value):
    v = str(value).strip()
    pair = re.fullmatch(r"([0-9]{1,2})\s*=\s*([2-5])\s*\+\s*([2-5])", v)
    if pair:
        total, a, b = map(int, pair.groups())
    elif re.fullmatch(r"[2-5][2-5](?:10|[4-9])", v):
        a, b, total = int(v[0]), int(v[1]), int(v[2:])
    else:
        return -1
    assert a + b == total, (v, a, b, total)
    return gg_pair(a, b)


def margin(value):
    return {"Y": 1, "POSITIVE": 1, "R1": 1, "R2": 1, "N": 0, "NEGATIVE": 0, "R0": 0}.get(
        str(value).strip().upper(), -1
    )


def symbol(x):
    s = str(x).strip().upper()
    if s in ("NAN", "NA", "NULL", "---", "") or not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]*", s):
        return None
    return ALIASES.get(s, s)


def numeric(x):
    try:
        return float(x) if 18 <= float(x) <= 110 else np.nan
    except (TypeError, ValueError):
        return np.nan


def code_stage(st):
    mt = re.search(r"T\s*([0-4])([ABC]?)", st.upper())
    mn = re.search(r"N\s*([01])", st.upper())
    return ("T" + mt[1] + mt[2].lower() if mt else "UNKNOWN", "N" + mn[1] if mn else "UNKNOWN")


def prepare(site, path, genes, anno, supp, age0):

    with gzip.open(path, "rt") as f:
        fields = collections.defaultdict(list)
        for header in f:
            if "matrix_table_begin" in header:
                break
            if header.startswith("!Sample_"):
                line = next(csv.reader([header.rstrip("\n")], delimiter="\t"))
                fields[line[0][8:]].append(line[1:])
        mat = pd.read_csv(f, sep="\t", index_col=0, comment="!")
        mat.index = mat.index.astype(str)
    assert (
        mat.index.is_unique
        and list(mat.columns) == fields["geo_accession"][0]
        and set(fields["platform_id"][0]) == {"GPL10558"}
    )
    out = []
    outcomes = []
    donors = set()
    for j, title in enumerate(fields["title"][0]):
        if not (title.lower().startswith("tumour tissue_") and "robotic radical" in title.lower()):
            continue
        d = norm_id(title.rsplit("_", 1)[-1])
        assert d and d not in donors
        donors.add(d)
        m = {}
        for row in fields["characteristics_ch1"]:
            k, sep, v = row[j].partition(": ")
            if sep:
                m[k.lower()] = v.strip()
        gsm = mat.columns[j]
        gr = m.get("tumour gleason", "")
        ma = margin(m.get("positive surgical margins (psm)"))
        outcomes.append({"Y": 1, "N": 0}.get(m.get("biochemical relapse (bcr)"), np.nan))
        gg = parse_grade(gr)
        sm = supp.get(d, [])
        assert sm and len({tuple(v[i] for i in (12, 20, 22, 23, 26)) for v in sm}) == 1
        assert gg_pair(sm[0][22], sm[0][23]) == gg and margin(sm[0][26]) == ma
        assert all(
            str(r[40] or "").strip().upper()
            == m.get("biochemical relapse (bcr)", "").strip().upper()
            for r in sm
        )
        u, v = code_stage(str(sm[0][20] or ""))
        age = numeric(sm[0][12])
        out.append(
            (
                gsm,
                [
                    age if np.isfinite(age) else age0,
                    gg,
                    PT.index(u if u in PT else "UNKNOWN"),
                    PN.index(v),
                    ma,
                ],
            )
        )
    x = mat[[r[0] for r in out]].copy()
    x.index = x.index.map(anno)
    x = x[x.index.isin(genes)].groupby(level=0, sort=True).median().T[genes].to_numpy()
    assert x.shape == ({"Cambridge": 112, "Stockholm": 94}[site], 20) and np.isfinite(x).all()
    return dict(
        x=x,
        raw_clinical=np.array([r[1] for r in out]),
        y=np.nan_to_num(outcomes, nan=-1).astype(int),
    )


def sources(directory, download):
    paths = {}
    for spec in obj(WEIGHTS.parent / "data/geo_sources.json"):
        path = directory / spec["file"]
        if not path.exists() and download:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".partial")
            if temp.exists():
                raise FileExistsError(temp)
            try:
                with urlopen(spec["url"], timeout=120) as source, temp.open("xb") as out:
                    shutil.copyfileobj(source, out)
                if hashlib.sha256(temp.read_bytes()).hexdigest() != spec["sha256"]:
                    raise ValueError("Source revision differs: " + path.name)
                temp.rename(path)
            finally:
                temp.unlink(missing_ok=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Unexpected source: " + path.name)
        paths[spec["key"]] = path
    return paths


def inputs(paths, model):
    genes = model["input_columns"][21:]
    with tarfile.open(paths["annotation"], "r:gz") as bundle:
        with bundle.extractfile("GPL10558-tbl-1.txt") as fd:
            ann = pd.read_csv(
                fd,
                sep="\t",
                header=None,
                usecols=[0, 12],
                dtype=str,
                keep_default_na=False,
                quoting=csv.QUOTE_NONE,
            )
    assert ann[0].is_unique
    mapping = dict(zip(ann[0], ann[12].map(symbol)))
    wb = openpyxl.load_workbook(paths["supplement"], read_only=True, data_only=True)
    supplement = collections.defaultdict(list)
    for row in wb.active.iter_rows(min_row=4, values_only=True):
        if row[3] == "TUMOUR" and row[4] == "RP":
            supplement[norm_id(row[0].split("_")[0])].append(row)
    wb.close()
    for site in ["Stockholm", "Cambridge"]:
        data = prepare(
            site, paths[site], genes, mapping, supplement, model["preprocessing"]["age_mean"]
        )
        data["probability"] = d_external(model, data)
        yield site, data


def run(raw, download=False, out=None, weights=WEIGHTS):
    model = obj(weights / "bcr/D.json")
    report = {}
    for site, r in inputs(sources(raw, download), model):
        mask = r["y"] >= 0
        y = r["y"][mask]
        p = r["probability"][mask]
        with threadpool_limits(limits=1):
            ci = bootstrap(y, p, {"Cambridge": 20261318, "Stockholm": 20261218}[site])
        stats = {
            "AUROC": roc_auc_score(y, p),
            "AP": average_precision_score(y, p),
            "Brier": float(np.mean((y - p) ** 2)),
        }
        for j, name in enumerate(["AUROC", "AP"]):
            stats.update({name + "_lo": ci[0, j], name + "_hi": ci[1, j]})
        saved = next(v for v in rows("table4.csv") if v["cohort"] == site)
        stats.update(n=len(y), events=int(y.sum()))
        print(site, stats, flush=True)
        for k, v in stats.items():
            compare(v, saved[k])
        report[site] = stats
        if out is not None:
            with (out / (site + ".npz")).open("xb") as f:
                np.savez_compressed(f, **r)
    return report
