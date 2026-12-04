"""Undervisited Radar: rank the games under 25,000 visits most likely to pass
100,000 visits within 30 days of a snapshot.

Method: a ridge regression (fitted offline on the kit's 12 public practice
snapshots) predicts log(next-30-days visits) from each game's recent level,
weighted growth slope, mechanistic growth projections with a staying-power
decay (favorites share + session length), spike/fade indicators, launch age
and the platform drift measured on established games. A lognormal tail turns
the prediction into a breakout probability. The ranked list length is chosen
by a seeded Monte Carlo that maximizes expected points under the scoring
bars, sampling the week kind (empty/quiet/normal/viral) from its drift
posterior and conditioning each sampled breakout set on that kind's
breakout-count range, so a dead week yields an empty list.
"""
import json
import math
import os
import random

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM = []
_s = 0.0
for _w in W:
    _s += _w
    CUM.append(_s)

# Fitted on the 12 public practice snapshots (ridge, standardized features).
WZ = [-0.233548, -0.047020, -0.050153, -0.043764, -0.339996, 0.056044, -0.169874,
      0.611235, -0.482641, 0.356141, -0.054647, 0.560525, -0.037250, 0.144131,
      0.009459, 0.047975, 0.039851, 0.505688, -0.087697, 0.027155, 0.307870,
      -0.385206, -0.283451, 0.343663, -0.023268, -0.045203, -0.081263, 0.092763,
      -0.828699, -0.071555, -0.232649, -0.358422, -0.054127, 0.121398, -0.016873,
      0.152190, 0.233542, -0.050858, 0.112427, -0.049403, 0.062267, 0.610327,
      0.427155, -0.244774, 0.077686, 1.453509]
MU = [4.807694, 4.712229, 4.624823, 8.060291, 0.020409, 0.012519, 0.008220,
      0.015882, 0.150961, 0.019273, 0.011135, -3.029543, -2.583437, -3.183280,
      -3.070589, 0.524672, 2.470336, 0.813309, 0.819757, 0.025756, 0.120371,
      0.040308, 3.927958, -2.400096, 0.205903, 0.420215, -0.520867, 0.430046,
      0.837569, 0.257309, 0.667311, 0.187323, 3.572775, 0.022366, 0.095484,
      0.127312, 0.852259, -0.016726, 0.002541, -0.002749, 11.446982, 0.740752,
      0.100937, 0.590444, -0.020586, 4.727516]
SD = [1.607639, 1.546112, 1.502240, 1.314990, 0.113502, 0.195368, 0.185661,
      0.087524, 0.710341, 0.093800, 0.184377, 2.264500, 3.218387, 1.916648,
      2.404269, 0.298470, 0.612921, 0.397850, 0.744931, 0.055282, 0.230517,
      0.085040, 2.428039, 2.434611, 0.183199, 0.362476, 0.566483, 0.179721,
      2.031899, 1.078337, 0.801776, 0.415084, 1.581743, 0.147869, 0.293882,
      0.333322, 0.287697, 0.184415, 0.018877, 0.054126, 0.071477, 1.973571,
      0.300466, 1.784350, 0.375227, 1.571009]
YMEAN = 8.009470
SIG_WZ = [0.038373, 0.148876]
SIG_MU = [0.075168, 0.127312]
SIG_SD = [0.087459, 0.333322]
SIG_YMEAN = -1.044578

KINDS = ["empty", "quiet", "normal", "viral"]
KIND_B = {"empty": 0.0, "quiet": 3.0, "normal": 6.0, "viral": 14.5}
# Breakout-count range each simulated week kind is kept within; the Monte
# Carlo conditions its sampled breakout sets on the sampled kind's range.
KIND_RANGE = {"empty": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
KIND_DRIFT = {"empty": (-0.0233, 0.004), "quiet": (-0.0084, 0.005),
              "normal": (0.0010, 0.004), "viral": (0.0269, 0.004)}
KIND_PRIOR = {"empty": 2 / 17, "quiet": 6 / 17, "normal": 3 / 17, "viral": 6 / 17}


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def wslope_level(dv):
    pts = [(i, math.log(x), x) for i, x in enumerate(dv) if x > 0]
    if not pts:
        return 0.0, 0.0
    if len(pts) == 1:
        return 0.0, pts[0][2]
    sw = sum(p[2] for p in pts)
    mx = sum(p[2] * p[0] for p in pts) / sw
    my = sum(p[2] * p[1] for p in pts) / sw
    den = sum(p[2] * (p[0] - mx) ** 2 for p in pts)
    sl = sum(p[2] * (p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    return sl, math.exp(my + sl * ((len(dv) - 1) - mx))


def game_feats(g, drift):
    dv = [float(x) for x in g["daily_visits"]]
    n = len(dv)
    visits = g["visits"]
    age = g["days_since_release"]
    favr = g["favorites"] / max(visits, 1)
    sess = g["avg_session_min"]
    sl, level = wslope_level(dv)
    pts = [(i, math.log(x)) for i, x in enumerate(dv) if x > 0]

    def sl_of(pp):
        if len(pp) < 2:
            return sl
        mx = sum(p[0] for p in pp) / len(pp)
        my = sum(p[1] for p in pp) / len(pp)
        den = sum((p[0] - mx) ** 2 for p in pp)
        return sum((p[0] - mx) * (p[1] - my) for p in pp) / den if den else sl

    sl5 = sl_of(pts[-5:])
    sl_e = sl_of(pts[:len(pts) // 2])
    sl_l = sl_of(pts[len(pts) // 2:])
    sl_prev = sl_of([(i, math.log(x)) for i, x in enumerate(dv[:-1]) if x > 0]) if n > 3 else sl
    L3 = sum(dv[-3:]) / min(3, n)
    L7 = sum(dv[-7:]) / min(7, n)
    lvl = 0.5 * level + 0.5 * L3
    mx = max(dv) if dv else 0.0
    argmx = dv.index(mx) if dv else 0
    tot = sum(dv)
    maxshare = mx / tot if tot else 0.0
    last2 = sum(dv[-2:]) / min(2, n)
    ups = sum(1 for i in range(max(1, n - 7), n) if dv[i] > dv[i - 1]) / max(1, min(7, n - 1))
    med_prev = median(dv[-8:-1]) if n >= 4 else (dv[-2] if n >= 2 else 0.0)
    jump_last = math.log((dv[-1] + 1) / (med_prev + 1)) if dv else 0.0
    spike = math.log((mx + 1) / (median([x for x in dv if x > 0]) + 1)) if pts else 0.0
    need30 = 100000 - visits
    gcap = max(-0.35, min(0.45, sl))
    stay = 0.6 * min(favr / 0.07, 2.0) + 0.4 * min(sess / 15.0, 2.0)
    tau_stay = 3.0 + 14.0 * stay

    def proj(tau, base, gg):
        s = 0.0
        for t in range(1, 31):
            ge = gg * tau * (1 - math.exp(-t / tau)) if tau != float("inf") else gg * t
            s += base * math.exp(ge + drift * t)
        return s

    new3 = 1.0 if age <= 3 else 0.0
    new4 = 1.0 if age <= 4 else 0.0
    act = [x for x in dv if x > 0]
    lvl_new = sum(act) / len(act) if act else 0.0
    p_stay = math.log(proj(tau_stay, lvl, gcap) + 1) - math.log(need30)
    return [
        math.log(lvl + 1), math.log(L3 + 1), math.log(L7 + 1), math.log(visits + 1),
        sl, sl5, sl_l - sl_e, sl * math.log(tot + 1) / 10.0, sl * math.log(lvl + 1),
        sl * (1 - new4), sl5 * (1 - new4),
        p_stay,
        math.log(proj(float("inf"), lvl, gcap) + 1) - math.log(need30),
        math.log(proj(5.0, lvl, gcap) + 1) - math.log(need30),
        math.log(proj(tau_stay, lvl, max(-0.35, min(0.45, sl5))) + 1) - math.log(need30),
        favr * 10, math.log(sess + 0.1), stay, stay * stay,
        favr * 10 * max(sl, 0), math.log(sess + 0.1) * max(sl, 0), stay * max(sl, 0),
        stay * math.log(lvl + 1), stay * p_stay,
        maxshare, (n - 1 - argmx) / 13.0, math.log((last2 + 1) / (mx + 1)), ups,
        jump_last, jump_last * max(0.0, 1 - abs(sl_prev) * 8), spike, spike * maxshare,
        math.log(age), 1.0 if age <= 1 else 0.0, new3, new4, len(pts) / 14.0,
        drift * 10, drift * 10 * max(sl, 0), drift * 10 * new3,
        math.log(need30), math.log(lvl_new + 1) * new4, stay * new4,
        math.log(lvl_new + 1) * stay * new4, drift * 10 * math.log(lvl_new + 1) * new4,
        math.log((dv[-1] if dv else 0) + 1),
    ]


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(feats, need30):
    mu = YMEAN + sum(w * (f - m) / s for w, f, m, s in zip(WZ, feats, MU, SD))
    lsig = SIG_YMEAN + sum(w * (f - m) / s for w, f, m, s in
                           zip(SIG_WZ, [abs(feats[4]), feats[35]], SIG_MU, SIG_SD))
    sig = max(0.5, min(3.0, math.exp(lsig) * 1.25))
    return 1.0 - phi((math.log(need30) - mu) / sig)


def kind_posterior(drift):
    post = {}
    for k in KINDS:
        mu, sd = KIND_DRIFT[k]
        post[k] = KIND_PRIOR[k] * math.exp(-0.5 * ((drift - mu) / sd) ** 2) / sd
    s = sum(post.values())
    return [post[k] / s for k in KINDS]


def odds_scale(probs, target):
    if target <= 0:
        return [min(p, 0.002) for p in probs]
    lo, hi = 1e-6, 1e6
    mid = 1.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        s = sum(mid * p / (1 - p + mid * p) if p < 1 else 1.0 for p in probs)
        if s < target:
            lo = mid
        else:
            hi = mid
    return [mid * p / (1 - p + mid * p) if p < 1 else 1.0 for p in probs]


def choose_length(probs, drift, draws=6000):
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    top = order[:10]
    post = kind_posterior(drift)
    cum = []
    s = 0.0
    for v in post:
        s += v
        cum.append(s)
    scaled = [odds_scale(probs, KIND_B[k]) for k in KINDS]
    rng = random.Random(20261204)
    ep = [0.0] * 11
    for _ in range(draws):
        u = rng.random()
        ki = 0
        while u > cum[ki]:
            ki += 1
        if KINDS[ki] == "empty":
            ep[0] += 5.0
            continue
        pk = scaled[ki]
        lo, hi = KIND_RANGE[KINDS[ki]]
        B = 0
        hits = [0.0] * len(top)
        top_set = {idx: r for r, idx in enumerate(top)}
        for _try in range(60):
            B = 0
            hits = [0.0] * len(top)
            for i, p in enumerate(pk):
                if rng.random() < p:
                    B += 1
                    r = top_set.get(i)
                    if r is not None:
                        hits[r] = W[r]
            if lo <= B <= hi:
                break
        if B == 0:
            ep[0] += 5.0
            continue
        den_base = min(B, 10)
        pref = 0.0
        for L in range(1, 11):
            if L <= len(top):
                pref += hits[L - 1]
            den = CUM[max(L, den_base) - 1]
            sc = pref / den
            ep[L] += 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
    best = 0
    for L in range(1, 11):
        if ep[L] > ep[best]:
            best = L
    return top[:best]


def solve(snapshot):
    games = snapshot.get("games", [])
    est = [wslope_level([float(x) for x in g["daily_visits"]])[0]
           for g in games if g.get("visits", 0) >= 25000]
    drift = median(est) if est else 0.0
    seen = set()
    ids = []
    probs = []
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if g.get("visits", 0) >= 25000:
            continue
        try:
            f = game_feats(g, drift)
            p = breakout_prob(f, 100000 - g["visits"])
        except Exception:
            continue
        ids.append(gid)
        probs.append(p)
    if not ids:
        return []
    picks = choose_length(probs, drift)
    return [ids[i] for i in picks]


def main():
    indir = os.environ.get("INPUT_DIR", "/input")
    outdir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(indir, name), encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            ranked = solve(snapshot)
        except Exception:
            ranked = []
        out_path = os.path.join(outdir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
