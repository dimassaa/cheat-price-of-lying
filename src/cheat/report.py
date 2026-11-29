"""Static report and the interactive lie-rate explorer."""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

from .design import LAMBDAS, TAUS


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _fmt(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def build_report(outdir: Path, *, mode: str, config: dict, digest: str) -> None:
    outdir = Path(outdir)
    sumdir = outdir / "summaries"
    figdir = outdir / "figures"
    repdir = Path("reports") if outdir.name == "artifacts" else outdir / "reports"
    repdir.mkdir(parents=True, exist_ok=True)
    hyp = _read_json(sumdir / "hypotheses.json")
    profile = _read_json(sumdir / "reduced_profile.json")
    surface = _read_csv(sumdir / "surface.csv")
    conv = _read_csv(sumdir / "convergence.csv")
    br = _read_csv(sumdir / "br.csv")
    pilot = _read_json(sumdir / "pilot.json")
    manifest = _read_json(outdir / "manifest.json") if (outdir / "manifest.json").exists() else {}
    gate = _read_json(outdir / "gate.json") if (outdir / "gate.json").exists() else {}

    h1, h2, h3, h4, h5 = (hyp.get(k, {}) for k in ("H1", "H2", "H3", "H4", "H5"))
    rob = hyp.get("robustness", {})
    fig_names = ["f1_convergence.png", "f2_reduced_strategy.png", "f3_cost_curve.png",
                 "f4_asymmetry.png", "f5_exploitability.png", "f6_counting.png",
                 "f7_engine_validation.png", "f8_play_length.png"]
    figs = {n: _b64(figdir / n) for n in fig_names if (figdir / n).exists()}
    fallback = repdir / "explorer_fallback.png"

    def img(name, alt, caption):
        if name not in figs:
            return ""
        return (f'<figure><img alt="{alt}" src="data:image/png;base64,{figs[name]}">'
                f'<figcaption>{caption}</figcaption></figure>')

    h1_line = (f"H1 statistic {_fmt(h1.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h1.get('ci_lo'))}, {_fmt(h1.get('ci_hi'))}]; decision: "
               f"{h1.get('decision', 'n/a')}.")
    h2_line = (f"H2 interior count {h2.get('statistic', 'n/a')} of 6; decision: "
               f"{h2.get('decision', 'n/a')}.")
    h3_line = (f"H3 Spearman rho {_fmt(h3.get('statistic'), 3)}, exact permutation p "
               f"{_fmt(h3.get('p'), 4)}; exploratory.")
    h4_line = (f"H4 point gap {_fmt(h4.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h4.get('ci_lo'))}, {_fmt(h4.get('ci_hi'))}], "
               f"|tau_g - tau_abs| = {_fmt(h4.get('abs_tau_gap'), 3)}; "
               f"{h4.get('decision', 'descriptive')}.")
    h5_line = (f"H5 statistic {_fmt(h5.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h5.get('ci_lo'))}, {_fmt(h5.get('ci_hi'))}]; decision: "
               f"{h5.get('decision', 'n/a')}.")
    lb = profile.get("exploitability_lower_bound_mb", 0.0)
    cap = 100.0 * profile.get("cap_mass", 0.0)
    if gate:
        gate_line = ("passed" if gate.get("passed") else
                     "FAILED: " + "; ".join(gate.get("failures", [])))
    else:
        gate_line = "not recorded"
    rob_rows = "".join(
        f"<tr><td>{k}</td><td>{v.get('check')}</td><td>{v.get('agree')}</td></tr>"
        for k, v in rob.items()
    )
    per_tau = h1.get("per_tau", [])
    tau_rows = "".join(
        f"<tr><td>{_fmt(r.get('tau'))}</td><td>{_fmt(r.get('lambda_star'), 1)}</td>"
        f"<td>{_fmt(r.get('c_over_mb'))}</td><td>{_fmt(r.get('c_under_mb'))}</td>"
        f"<td>{_fmt(r.get('D_mb'))}</td></tr>"
        for r in per_tau
    )
    br_rows = "".join(
        f"<tr><td>{r['target']}</td><td>{r['br_policy']}</td>"
        f"<td>{_fmt(r['ev_mb'])}</td><td>[{_fmt(r['ev_lo'])}, {_fmt(r['ev_hi'])}]</td></tr>"
        for r in br
    )
    conv_rows = "".join(
        f"<tr><td>{r['strategy']}</td><td>{r['achieved_iteration']}</td>"
        f"<td>{_fmt(r['nashconv_mb'])}</td><td>{_fmt(r['exploitability_lower_bound_mb'])}</td></tr>"
        for r in conv
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What does lying cost in ruled Cheat?</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:900px;margin:2rem auto;
padding:0 1rem;line-height:1.5;color:#222;background:#fff}}
h1{{font-size:1.55rem}} h2{{font-size:1.2rem;margin-top:2rem}}
figure{{margin:1.4rem 0}} img{{max-width:100%;height:auto;border:1px solid #eee}}
figcaption{{font-size:.85rem;color:#555;margin-top:.35rem}}
table{{border-collapse:collapse;width:100%;font-size:.9rem;margin:.8rem 0}}
th,td{{border-bottom:1px solid #ddd;padding:.35rem .4rem;text-align:left}}
code{{background:#f5f5f5;padding:.1rem .25rem;border-radius:2px}}
.note{{background:#f7f7f7;border-left:3px solid #0072B2;padding:.7rem 1rem;margin:1rem 0}}
</style></head><body>
<h1>What does lying cost in the ruled 52-card game of Cheat, across lie rates and suspicion policies?</h1>
<p><strong>Mode:</strong> {mode}. <strong>Config digest:</strong> <code>{digest[:16]}…</code>.
<strong>Cells:</strong> {manifest.get('n_cells', 'n/a')} (286 unique grid cells plus five H4 cells).
<strong>Games/cell:</strong> {config.get('n_blocks')} blocks &times; {config.get('deals_per_block')} deals &times; 2 seats.</p>
<div class="note">
<p>This is a Phase A artifact run. The headline object is the fully crossed full-game simulation;
the CFR+ arm is exploratory and secondary. Its number is <strong>exploitable by at least
{_fmt(lb)} mb/game</strong>, a feasible-deviation gain and a lower bound. No ε-Nash certificate,
no equilibrium, no perfect-recall claim and no convergence guarantee is made.</p>
<p>The 177,060-information-set game is an acknowledged abstraction of the ruled game: it uses a
9-card deck and forgets the public-reveal ledger. No number here bounds the 52-card game's
exploitability, value or lie rate from above.</p>
</div>

<h2>Headline results</h2>
<p>{h1_line}</p>
<p>{h2_line}</p>
<p>{h5_line}</p>
<p>Secondary exploratory arm: {h3_line} {h4_line}</p>
<p>CFR average-profile cap mass {cap:.1f}% at the {config.get('max_plays')}-play cap; play-length
mean {_fmt(profile.get('play_length', {}).get('mean'), 1)}, median
{_fmt(profile.get('play_length', {}).get('median'), 1)}, p90
{_fmt(profile.get('play_length', {}).get('p90'), 1)} plays.</p>

<h2>Cost of deviating in lie rate</h2>
<table><thead><tr><th>tau</th><th>lambda* (training)</th><th>over-lying mb</th>
<th>under-lying mb</th><th>D(tau) mb</th></tr></thead><tbody>{tau_rows}</tbody></table>
{img('f3_cost_curve.png', 'Cost curve by suspicion',
     'Cost of deviating from the training-half optimum, field of six opponents; bands are 95% paired block-bootstrap intervals. Green marks lambda*, dotted marks lambda_abs. n per cell = ' + str(config.get('n_blocks', 0) * config.get('deals_per_block', 0) * 2) + ' games.')}
{img('f4_asymmetry.png', 'Over and under lying costs',
     'Over-lying and under-lying costs at a normalised 0.2 rate change; intervals are 95% paired bootstrap intervals over evaluation blocks.')}

<h2>Secondary CFR+ arm</h2>
<table><thead><tr><th>strategy</th><th>achieved iteration</th><th>G (mb)</th>
<th>exploitability lower bound G/2 (mb)</th></tr></thead><tbody>{conv_rows}</tbody></table>
{img('f1_convergence.png', 'Feasible deviation gain over iterations',
     'Feasible-deviation gain G in mb/game (1000 mb = 1 game) at the achieved checkpoints for the average and current strategies. The dotted T^-1/2 line is a visual reference only, not a claimed convergence rate.')}
{img('f2_reduced_strategy.png', 'Reduced profile by class',
     'Average-profile lie choice by rank and challenge probability by information-set class on the 9-card abstraction. Probabilities are exact for the computed profile.')}

<h2>Best response within the 69-policy class</h2>
<table><thead><tr><th>target</th><th>best candidate</th><th>EV mb</th><th>95% CI</th></tr></thead><tbody>{br_rows}</tbody></table>
{img('f5_exploitability.png', 'In-class best-response payoff',
     'Best in-class payoff against each fixed target. This is a lower-bound input within class P, not full-game exploitability.')}

<h2>Card counting</h2>
{img('f6_counting.png', 'Counting changes the value of lying',
     'EV difference between the counting and no-counting belief opponents at tau = 0.50; intervals combine the two cell intervals.')}
<p>{h5_line}</p>

<h2>Robustness</h2>
<table><thead><tr><th>check</th><th>comparison</th><th>agrees</th></tr></thead><tbody>{rob_rows}</tbody></table>

<h2>Engine validation and play length</h2>
{img('f7_engine_validation.png', 'Engine validation',
     'Exact tree value versus sampled value for uniform, average and current profiles on the reduced game; error bars are one standard error.')}
{img('f8_play_length.png', 'Play length distribution',
     'Play-length histogram for the full-game grid and the CFR average profile; annotations give the CFR mean and cap mass. Cap/stalling is a property of the rule variant.')}

<h2>Degeneracy gate</h2>
<p>Preregistered G1-G6: {gate_line}.</p>

<h2>Threats to validity</h2>
<ul>
<li>The challenge rule is a one-line belief posterior about the opponent's lie rate, backed by a precomputed hypergeometric table. It is not an exact belief over hand shapes and still ignores the face-down pile split; its values are checked against brute-force enumeration in the test suite.</li>
<li>The reduced game is an abstraction (9 cards, 4/5 deal, forgotten public reveals). It is not the ruled 52-card game, and the CFR number is a lower bound only.</li>
<li>The penalty card and the play cap are rule additions; both are disclosed, and the penalty/cap necessity proof is in the tests.</li>
<li>The best-response operator is restricted to a 69-policy class; it is an approximate exploiter and a lower bound.</li>
<li>No human play data are used; all opponents are constructed.</li>
</ul>

<h2>Reproducibility</h2>
<p>Commands: <code>make setup</code>, <code>make test</code>, <code>make smoke</code>,
<code>make full</code>, <code>make verify</code>. Summaries and figures are produced only by code
from the committed seeds and config digest; the manifest records the digest, versions, timings and
the preregistration commit. An interactive explorer is at <a href="explorer.html">explorer.html</a>.</p>
<p>Pilot sigma_d {_fmt(pilot.get('sigma_d'), 4)}; recommended n {pilot.get('n_recommended')};
MDE {_fmt(pilot.get('mde_mb'))} mb/game.</p>
</body></html>
"""
    (repdir / "index.html").write_text(html)

    # Explorer -----------------------------------------------------------
    opponents = ["O1", "O2", "O3", "O4", "O5", "O6"]
    lams = list(LAMBDAS)
    taus = list(TAUS)
    ev = {o: [[0.0] * len(taus) for _ in lams] for o in opponents}
    chal = {o: [[0.0] * len(taus) for _ in lams] for o in opponents}
    for r in surface:
        lam = round(float(r["lambda_param"]), 3)
        tau = round(float(r["tau"]), 3)
        if lam not in lams or tau not in taus:
            continue
        i, j = lams.index(lam), taus.index(tau)
        ev[r["opponent"]][i][j] = float(r["ev_mb"])
        chal[r["opponent"]][i][j] = float(r["challenge_rate"])
    for o in ("O1", "O2"):
        for i in range(len(lams)):
            base = ev[o][i][taus.index(0.5)]
            basec = chal[o][i][taus.index(0.5)]
            for j in range(len(taus)):
                ev[o][i][j] = base
                chal[o][i][j] = basec
    star = {f"{float(r['tau']):.2f}": r["lambda_star"] for r in h1.get("per_tau", [])}
    payload = {"ev": ev, "challenge": chal, "lambda": lams, "tau": taus,
               "lambda_star": star, "lambda_abs": profile.get("lambda_abs_pooled", 0.0)}
    fb = _b64(fallback) if fallback.exists() else ""
    explorer = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cheat lie-rate explorer</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222}}
label{{display:block;margin:.8rem 0 .2rem}} input[type=range]{{width:100%}}
output{{font-variant-numeric:tabular-nums;font-weight:600}}
.card{{border:1px solid #ddd;border-radius:6px;padding:1rem;margin:1rem 0}}
.val{{font-size:1.6rem;font-weight:650}}
</style></head><body>
<h1>Lie-rate explorer</h1>
<p>Interactive view of the measured full-game surface. The static fallback is committed as
<code>explorer_fallback.png</code>.</p>
<div class="card">
<label for="opp">Opponent</label>
<select id="opp">{''.join(f'<option value="{o}">{o}</option>' for o in opponents)}</select>
<label for="lam">Conditional lie rate lambda_param: <output id="lamv">0.10</output></label>
<input id="lam" type="range" min="0" max="1" step="0.02" value="0.10">
<label for="tau">Suspicion tau: <output id="tauv">0.50</output></label>
<input id="tau" type="range" min="0.05" max="0.99" step="0.01" value="0.50">
<p>EV/game: <span class="val" id="ev">–</span> mb</p>
<p>Challenge rate: <span id="cr">–</span></p>
<p>Distance to the field optimum at the nearest tau: <span id="dist">–</span></p>
</div>
<div class="card"><img alt="Static fallback contour of the EV surface" style="max-width:100%"
src="data:image/png;base64,{fb}"></div>
<script>
const D = {json.dumps(payload)};
const opp = document.getElementById('opp'), lam = document.getElementById('lam'),
      tau = document.getElementById('tau');
function interp(grid, l, t){{
  const L=D.lambda, T=D.tau;
  let i=0; while(i<L.length-2 && L[i+1]<l) i++;
  let j=0; while(j<T.length-2 && T[j+1]<t) j++;
  const fx=(l-L[i])/(L[i+1]-L[i]), fy=(t-T[j])/(T[j+1]-T[j]);
  const a=grid[i][j]*(1-fx)+grid[i+1][j]*fx;
  const b=grid[i][j+1]*(1-fx)+grid[i+1][j+1]*fx;
  return a*(1-fy)+b*fy;
}}
function nearestTau(t){{ let b=D.tau[0]; for(const x of D.tau) if(Math.abs(x-t)<Math.abs(b-t)) b=x; return b; }}
function draw(){{
  const o=opp.value, l=parseFloat(lam.value), t=parseFloat(tau.value);
  document.getElementById('lamv').textContent=l.toFixed(2);
  document.getElementById('tauv').textContent=t.toFixed(2);
  const e=interp(D.ev[o], l, t), c=interp(D.challenge[o], l, t);
  document.getElementById('ev').textContent=e.toFixed(1);
  document.getElementById('cr').textContent=(100*c).toFixed(1)+'%';
  const tg=nearestTau(t), s=D.lambda_star[tg.toFixed(2)];
  document.getElementById('dist').textContent=(s===undefined)?'n/a':Math.abs(l-s).toFixed(2);
}}
for(const el of [opp,lam,tau]) el.addEventListener('input', draw);
draw();
</script></body></html>
"""
    (repdir / "explorer.html").write_text(explorer)
