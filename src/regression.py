"""Logistic regression fits used in Tables 2–4 and Figure B5."""

import numpy as np
from scipy.special import expit, logit, ndtri
from scipy.stats import rankdata
from scipy.optimize import minimize


def fit_D(clinical_array, labels, times, rna):
    """One ordered clinical and 20-gene model. All 269 fitting records enter the binary loss."""
    C = clinical_array[:269].copy()
    y = labels[:269].copy()
    t = times.copy()
    X = rna[:269].copy()
    assert (C.shape, X.shape, len(y), y.sum(), t.shape) == ((269, 21), (269, 20), 269, 33, (269, 3))
    assert (
        np.all(C[:, 1:5].sum(1) == 1)
        and np.all(C[:, 5:12].sum(1) == 1)
        and np.all(C[:, 12:15].sum(1) == 1)
    )
    assert np.allclose(C[:, 17], C[:, 1:5].argmax(1) / 3) and np.all(C[:, 18] == C[:, 8:11].sum(1))
    genes = "KLK3 KLK2 STEAP4 TMPRSS2 FKBP5 ALDH1A3 NKX3-1 PLPP1 PMEPA1 PART1 CHGA SYP CHGB ENO2 ELAVL4 NKX2-1 SCG3 CHRNB2 SCN3A PCSK1".split()
    clinical = "age_z GG1 GG2 GG3 GG45 T2a T2b T2c T3a T3b T4 unknown_pT N0 N1 unknown_pN PSA_rank PSA_available grade_scaled pT3_or_above positive_margin missing_margin".split()
    # Direction matrix for regularization only. C @ A gives grade thresholds, tumour extent, nodal and margin flags.
    A = np.zeros((21, 7))
    for i in range(3):
        A[i + 2 : 5, i] = 1
    for k, (yes, unknown) in enumerate([([18], 11), ([9, 10], 11), ([13], 14), ([19], 20)]):
        A[yes, k + 3] = 1.0
        A[unknown, k + 3] = C[C[:, unknown] == 0][:, yes].sum(1).mean()
    ranks = ndtri((rankdata(X, axis=0, method="average") - 0.5) / len(X))
    sd = X.std(0)
    shrink = np.minimum(sd / np.median(sd), 1.0)
    # One design matrix, one linear predictor, one optimization. Raw 41 coefficients are optimized.
    M = np.c_[C, ranks * shrink]
    mean = M.mean(0)
    Z = M - mean
    ok = t[:, 1].astype(bool)
    time = t[ok, 0] / 365.25
    event = t[ok, 2].astype(int)
    assert (
        ok.sum() == 228 and event.sum() == 25 and np.array_equal(event, y[ok]) and np.all(time > 0)
    )
    exp_time = np.c_[np.minimum(time, 1), np.clip(time - 1, 0, 2), np.maximum(time - 3, 0)]
    J = event[:, None] * np.eye(3)[np.searchsorted([1.0, 3.0], time, side="left")]
    prior = np.log((J.sum(0) + 0.5) / (exp_time.sum(0) + 1.0))

    def objective(v):
        beta = v[:41]
        b = v[41]
        a = v[42:45]
        aux = v[45:]
        # Structured ridge on ONE clinical coefficient vector. No separate score is predicted for the penalty.
        error = beta.copy()
        error[:21] -= A @ aux
        z = Z @ beta
        loss = (
            np.mean(np.logaddexp(0, z + b) - y * (z + b)) + 0.20 * error @ error + 0.02 * aux @ aux
        )
        db = (expit(z + b) - y) / len(y)
        eta = z[ok, None] + a
        H = exp_time * np.exp(eta)
        delta = H - J
        loss += 0.35 * (np.mean((H - J * eta).sum(1)) + 0.005 * (a - prior) @ (a - prior))
        grad = Z.T @ db + 0.4 * error + 0.35 * Z[ok].T @ delta.sum(1) / len(time)
        return (
            loss,
            np.r_[
                grad,
                db.sum(),
                0.35 * (delta.mean(0) + 0.01 * (a - prior)),
                0.04 * aux - 0.4 * A.T @ error[:21],
            ],
        )

    initial = np.r_[np.zeros(41), logit(y.mean()), prior, np.zeros(7)]
    res = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 45 + [(0, None)] * 7,
        options={"maxiter": 1000, "gtol": 1e-10, "ftol": 1.0e-14, "maxls": 60},
    )
    assert res.success and np.isfinite(res.x).all()
    grad = res.jac.copy()
    grad[45:] = np.where(res.x[45:] == 0, np.minimum(grad[45:], 0.0), grad[45:])
    assert max(abs(grad)) < 1e-6
    b = res.x[:41].copy()
    bias = float(res.x[41] - mean @ b)
    b[21:] *= shrink
    assert np.all(b != 0) and b.shape == (41,)
    np.testing.assert_allclose(
        np.c_[C, ranks] @ b + bias, Z @ res.x[:41] + res.x[41], rtol=0, atol=1e-12
    )
    out = {
        "name": "TCGA_clinical_RNA20_ordered_logistic",
        "model_type": "single logistic regression",
        "input_columns": clinical + genes,
        "coef": b.tolist(),
        "intercept": bias,
        "preprocessing": {
            "age_mean": 60.561338289962826,
            "age_sd": 6.837529804129769,
            "grade_missing": C[:, 1:5].mean(0).tolist(),
            "RNA": "normal quantile of gene midrank in a chip cohort or TCGA training empirical distribution for RNA-seq",
        },
        "fit_n": len(y),
        "fit_events": int(y.sum()),
    }
    return out


def exposure(t):
    return np.column_stack((np.clip(t, 0, 1), np.clip(t - 1, 0, 2), np.maximum(t - 3, 0)))


def fit_timed(x, y, rec):
    duration = np.array([(r["duration"] or 0) / 365.25 for r in rec])
    valid = np.array([r["usable"] for r in rec])
    event = np.array([r["event"] for r in rec], int)
    assert (
        (duration[valid] > 0).all() and np.all(event[valid] == y[valid]) and set(y[valid]) == {0, 1}
    )
    use = np.ones(len(y), bool)
    u = x[valid]
    t = duration[valid]
    d = event[valid]
    E = exposure(t)
    iv = np.searchsorted([1.0, 3.0], t, side="left")
    D = np.zeros_like(E)
    D[np.arange(len(t)), iv] = d
    prior = np.log((D.sum(0) + 0.5) / (E.sum(0) + 1.0))
    n = x.shape[1]
    alpha = 0.35

    def loss(v):
        beta, bias = v[:n], v[n]
        f = x[use] @ beta + bias
        yy = y[use]
        val = np.mean(np.logaddexp(0, f) - yy * f) + 0.05 * np.dot(beta, beta)
        err = (expit(f) - yy) / len(yy)
        grad = x[use].T @ err + 0.10 * beta
        a = v[n + 1 :]
        risk = u @ beta
        eta = risk[:, None] + a
        H = E * np.exp(eta)
        net = H - D
        val += alpha * (np.mean((H - D * eta).sum(1)) + 0.005 * np.dot(a - prior, a - prior))
        grad += alpha * (u.T @ net.sum(1)) / len(t)
        return val, np.r_[grad, err.sum(), alpha * (net.mean(0) + 0.01 * (a - prior))]

    init = np.r_[np.zeros(n), logit(np.mean(y[use]))]
    if alpha:
        init = np.r_[init, prior]
    out = minimize(
        loss, init, jac=True, method="L-BFGS-B", options=dict(maxiter=600, ftol=1e-12, gtol=1e-7)
    )
    assert out.success and np.isfinite(out.x).all() and np.max(abs(out.jac)) < 2e-5
    return dict(
        beta=out.x[:n],
        bias=float(out.x[n]),
        lograte=out.x[n + 1 :],
        iterations=int(out.nit),
        loss=float(out.fun),
        binary_fit=int(use.sum()),
        timed_fit=len(t) if alpha else 0,
        timed_events=int(d.sum()) if alpha else 0,
    )
