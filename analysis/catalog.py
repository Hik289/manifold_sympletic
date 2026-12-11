"""Names of methods and settings, and the metrics read from a run record."""
METHODS = ["adam", "penalty", "cayley", "expo", "tri", "rsgd_l", "lieadam", "rsgd_e", "ours"]
ROWNAME = {"adam": "Adam, unconstrained", "penalty": "Adam + penalty", "cayley": "Cayley coordinates",
           "expo": "Exponential coordinates", "tri": "Triangular factors", "rsgd_l": "RSGD, left-invariant",
           "lieadam": "Lie-algebra Adam", "rsgd_e": "RSGD, Euclidean", "ours": "SymplecticAdam (ours)",
           "ours_noprec": "without Lyapunov solve", "ours_scalar": "one second moment",
           "ours_elem": "entrywise second moment", "ours_nomom": "without momentum",
           "ours_geo": "geodesic step", "ours_cayley": "Cayley step"}
TEACHER_COLS = [("chain8_m1_t0.1", r"$1$", r"$0.1$"), ("chain8_m1_t0.45", r"$1$", r"$0.45$"),
                ("chain8_m1e2_t0.1", r"$10^2$", r"$0.1$"), ("chain8_m1e2_t0.45", r"$10^2$", r"$0.45$"),
                ("chain8_m1e4_t0.1", r"$10^4$", r"$0.1$"), ("chain8_m1e4_t0.45", r"$10^4$", r"$0.45$"),
                ("chain16_m1e2_t0.2", r"$10^2$", r"$0.2$")]
TEACHER_LABELS = [(s, ("n=16, " if s.startswith("chain16") else "") + "r=" + r.strip("$").replace("10^", "1e")
                   + ", tau=" + t.strip("$")) for s, r, t in TEACHER_COLS]
STRESS_COLS = [(f"chain8_m1_t0.2_s{s}", f"s={s}") for s in ["0", "0.5", "1", "1.5", "2", "2.5", "3"]]
FLOOR = 1e-13   # errors below this are at the level of double-precision rounding


def metric(r, key):
    if r is None or r.get("diverged"):
        return None
    if key == "eparam":
        return r.get("energy_param_err")
    if key.startswith("roll"):
        return r["rollout"].get(key[4:])
    if key.startswith("energy"):
        return r["energy"].get(key[6:])
    return r["best"][key]


def epochs_to(r, thr=1e-12):
    if r is None or r.get("diverged") or "hist" not in r:
        return None
    return next((h["epoch"] for h in r["hist"] if h["test"] <= thr), None)
