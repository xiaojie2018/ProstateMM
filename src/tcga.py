"""TCGA input preparation. The local manifest, file linkages and all outputs stay private."""

from pathlib import Path
import hashlib
import math
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from analysis import obj, PT, PN
from check_results import rows as table, ssgsea
from engine import save

SEED = 20261110
OPS = {
    "Open Radical Prostatectomy",
    "Laparoscopic Radical Prostatectomy w/Robotics",
    "Laparoscopic Radical Prostatectomy w/o Robotics",
}
GENES = [r["matrix_symbol"] for r in table("tableS1.csv")]


def assignment(rows):
    """The historical constrained split. Authorised membership takes priority on replay."""
    n = len(rows)
    t2 = np.array([r["task2_eligible"] for r in rows])
    cohorts = {"task1": np.ones(n, bool), "task2": t2}
    aa = []
    lo = []
    hi = []
    constraints = []

    def add(name, mask, lower=None, upper=None):
        mask = np.asarray(mask, bool)
        total = int(mask.sum())
        if not total:
            return
        lower = math.floor(total * 0.2 + 1e-9) if lower is None else int(lower)
        upper = math.ceil(total * 0.2 - 1e-9) if upper is None else int(upper)
        aa.append(mask.astype(float))
        lo.append(lower)
        hi.append(upper)
        constraints.append({"name": name, "total": total, "test_min": lower, "test_max": upper})

    for name, mask in cohorts.items():
        target = math.ceil(int(mask.sum()) * 0.2 - 1e-9)
        add(name + "/total", mask, target, target)
        for key in [
            "grade_group4",
            "task2_raw_label",
            "bcr_quality_status",
            "pT",
            "pN",
            "age_band",
            "followup_band",
            "psa_record_missing",
        ]:
            for value in sorted({str(r[key]) for i, r in enumerate(rows) if mask[i]}):
                add(f"{name}/{key}/{value}", mask & np.array([str(r[key]) == value for r in rows]))
        positive = mask & np.array([r["task2_raw_label"] == 1 for r in rows])
        target = math.floor(int(positive.sum()) * 0.2 + 0.5)
        add(name + "/positive_count", positive, target, target)
    keys = [(r["grade_group4"], str(r["task2_raw_label"])) for r in rows]
    for key in sorted(set(keys)):
        add("joint/" + str(key), [v == key for v in keys])
    objective = np.array(
        [
            int(hashlib.sha256(f"{SEED}|{r['patient_id']}".encode()).hexdigest()[:13], 16) / 16**13
            for r in rows
        ]
    )
    sol = milp(
        c=objective,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csr_matrix(np.vstack(aa)), lo, hi),
        options={"time_limit": 120, "mip_rel_gap": 0.0},
    )
    assert sol.success, (sol.status, sol.message)
    x = np.rint(sol.x).astype(int)
    actual = np.vstack(aa) @ x
    assert np.all(actual >= np.array(lo)) and np.all(actual <= np.array(hi))
    return ["evaluation" if bit else "fit" for bit in x]


def patient(path, key):
    p = ET.parse(path).getroot()
    for node in p.iter():
        node.tag = node.tag.split("}")[-1]
    if p.tag != "patient":
        p = p.find(".//patient")
    if p is None or p.findtext("bcr_patient_barcode", "").strip() != key:
        raise ValueError("Clinical linkage")
    return p


def txt(node, name):
    return (node.findtext(name) or "").strip()


def preoperative(s):
    fields = {}
    for path in s.get("cqcf_xml", []):
        p = patient(path, s["patient_id"])
        for wrapper, keys in (
            ("clinical_cqcf", {"psa_result_preop": "1806", "days_to_preop_psa": "3335436"}),
            (
                "biospecimen_cqcf",
                {
                    "method_of_sample_procurement": "3103514",
                    "days_to_sample_procurement": "3288495",
                },
            ),
        ):
            for w in p.findall(wrapper):
                for k, code in keys.items():
                    for node in w.findall(k):
                        assert k not in fields and node.get("cde") == code
                        fields[k] = (node.text or "").strip()
    v, t, m, u = [
        fields.get(k)
        for k in [
            "psa_result_preop",
            "days_to_preop_psa",
            "method_of_sample_procurement",
            "days_to_sample_procurement",
        ]
    ]
    if v and t and u and m in OPS and float(v) > 0 and float(t) < float(u):
        return float(v)
    return None


def clinical(s):
    key = s["patient_id"]
    p = patient(s["clinical_xml"], key)

    def days(name):
        return sorted({float(i.text) for i in p.iter(name) if (i.text or "").strip()})

    flag = txt(p, "biochemical_recurrence").upper()
    y = {"YES": 1, "NO": 0, "": -1}[flag]
    age = float(txt(p, "age_at_initial_pathologic_diagnosis"))
    a, b, total = [
        int(txt(p, "stage_event/gleason_grading/" + k))
        for k in ("primary_pattern", "secondary_pattern", "gleason_score")
    ]
    assert a in (3, 4, 5) and b in (3, 4, 5) and a + b == total
    gg = {(3, 3): 0, (3, 4): 1, (4, 3): 2}.get((a, b), 3)
    stage = "stage_event/tnm_categories/pathologic_categories/pathologic_"
    pt, pn = (txt(p, stage + k) or None for k in ("T", "N"))
    margin = txt(p, "residual_tumor").upper()
    assert margin in ("R0", "R1", "R2", "RX", "")
    first = days("days_to_first_biochemical_recurrence")
    contact = max(days("days_to_last_followup"), default=None)
    typed = any("biochemical" in (q.text or "").lower() for q in p.iter("new_neoplasm_event_type"))
    follow = contact is not None and contact > 0
    event = y == 1 and len(first) == 1 and follow and 0 < first[0] <= contact
    censor = y == 0 and not (typed or any(v > 0 for v in first)) and follow
    timing = [first[0] if event else contact if censor else 0, int(event or censor), int(event)]
    if any(v < 0 for v in first):
        quality = "invalid_event_time"
    elif y == 0 and (typed or first):
        quality = "discordant_requires_adjudication"
    elif y == 1:
        quality = "recorded_positive"
    elif y == 0:
        quality = "observed_negative" if follow else "negative_without_followup"
    else:
        quality = "unknown_with_evidence" if typed or first else "unknown"
    return dict(
        patient_id=key,
        age=age,
        pT=pt,
        pN=pn,
        gg=gg,
        bcr=y,
        margin=margin,
        psa=preoperative(s),
        timing=timing,
        task2_eligible=y >= 0,
        grade_group4=["GG1", "GG2", "GG3", "GG4_5"][gg],
        task2_raw_label=None if y < 0 else y,
        bcr_quality_status=quality,
        psa_record_missing=not bool(txt(p, "stage_event/psa/psa_value")),
        age_band="under55" if age < 55 else "55to64" if age < 65 else "65plus",
        followup_band=(
            "missing"
            if contact is None or contact < 0
            else "0to365" if contact <= 365 else "366to1095" if contact <= 1095 else "over1095"
        ),
    )


def design(records):
    rows = [r for r in records if r["bcr"] >= 0]
    age = np.array([r["age"] for r in rows[:269]])
    ref = np.sort([r["psa"] for r in rows[:269] if r["psa"] is not None])
    assert len(ref) == 126

    def hot(v, names):
        return np.eye(len(names))[names.index(v) if v in names else -1]

    def vector(r):
        v = r["psa"]
        rank = (
            (ref.searchsorted(v, "left") + ref.searchsorted(v, "right")) / len(ref) - 1
            if v is not None
            else 0.0
        )
        return [
            np.clip((r["age"] - age.mean()) / age.std(), -4, 4),
            *np.eye(4)[r["gg"]],
            *hot(r["pT"], PT),
            *hot(r["pN"], PN),
            rank,
            v is not None,
            r["gg"] / 3.0,
            r["pT"] in ("T3", "T3a", "T3b", "T4"),
            r["margin"] in ("R1", "R2"),
            r["margin"] in ("", "RX"),
        ]

    return np.array([vector(r) for r in rows], float), ref


def expression(path):
    x = pd.read_csv(path, sep="\t", comment="#")
    x = x[x.gene_id.str.startswith("ENSG")]
    assert x.gene_id.is_unique and x.gene_name.notna().all()
    assert np.isfinite(x.tpm_unstranded).all() and (x.tpm_unstranded >= 0).all()
    coding = set(x.loc[x.gene_type == "protein_coding", "gene_name"]) | set(GENES)
    return np.log2(x.groupby("gene_name").tpm_unstranded.sum().loc[sorted(coding)] + 1)


def prepare(index, out):
    spec = obj(index)
    assert len(spec) == len({s["patient_id"] for s in spec}) == 395
    rec = [clinical(s) for s in spec]
    split = [s.get("split") for s in spec]
    if all(k is None for k in split):
        split = assignment(rec)
    assert split.count("fit") == 316 and split.count("evaluation") == 79
    order = sorted(range(395), key=lambda i: split[i] != "fit")
    cases = []
    slides = {}
    seen = set()
    seen_rna = set()
    cohort = []
    idx = []
    x = []
    for j, i in enumerate(order):
        r = rec[i]
        s = spec[i]
        keys = []
        for slide in s["slides"]:
            svs = Path(slide["svs"]).resolve()
            assert svs not in seen
            seen.add(svs)
            keys.append("S%04d" % (len(slides) + 1))
            slides[keys[-1]] = slide
        assert keys
        if r["bcr"] >= 0:
            paths = s["rna"] if isinstance(s["rna"], list) else [s["rna"]]
            (fingerprint,) = {hashlib.sha256(Path(p).read_bytes()).digest() for p in paths}
            assert fingerprint not in seen_rna
            seen_rna.add(fingerprint)
            x.append(expression(paths[0]))
            idx.append(j)
        cohort.append(r)
        cases.append(
            dict(
                split=split[i],
                slides=keys,
                arne=None,
                **{k: r[k] for k in ("gg", "age", "pT", "pN", "bcr")},
            )
        )
    assert len(slides) == 441 and len(x) == 337 and sum(k < 316 for k in idx) == 269
    genes = x[0].index.tolist()
    assert len(genes) == 19939 and all(row.index.equals(x[0].index) for row in x)
    a = np.stack(x)
    selected = a[:, [genes.index(k) for k in GENES]]
    for i, score in zip(idx, ssgsea(a, genes), strict=True):
        cases[i]["arne"] = score.tolist()
    c, ref = design(cohort)
    times = np.array([cohort[i]["timing"] for i in idx[:269]], float)
    assert times[:, 1:].sum(0).tolist() == [228, 25]
    y = np.array([cases[i]["bcr"] for i in idx])
    assert [int(y[:269].sum()), int(y[269:].sum())] == [33, 8]
    assert [
        np.bincount([q["gg"] for q in part]).tolist() for part in (cases[:316], cases[316:])
    ] == [[30, 96, 71, 119], [8, 23, 18, 30]]
    seeds = np.array(
        [
            [
                [
                    int(
                        hashlib.sha256(f"{seed}|{epoch}|{r['patient_id']}".encode()).hexdigest()[
                            :8
                        ],
                        16,
                    )
                    for r in cohort[:316]
                ]
                for epoch in range(1, 55)
            ]
            for seed in (2026, 2027, 2028)
        ],
        dtype=np.uint32,
    )
    from calibration import split

    np.save(out / "development_indices.npy", split(cohort[:316]))
    save(out / "patients.json", cases)
    save(out / "slide_index.json", slides)
    save(out / "background.json", genes)
    np.savez_compressed(out / "clinical.npz", C=c, Y=y, patient=idx, train_times=times)
    np.savez_compressed(out / "tile_seeds.npz", seeds=seeds)
    np.savez_compressed(out / "expression.npz", log2_tpm=a)
    np.savez_compressed(out / "rna20.npz", x=selected)
    np.savez_compressed(
        out / "reference.npz", sorted_train=np.sort(selected[:269], axis=0), psa=ref
    )
