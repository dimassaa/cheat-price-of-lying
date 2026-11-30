"""Static report and the interactive (lie rate, call probability) explorer."""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

from .design import C_GRID, LAMBDAS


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

    h1 = hyp.get("H1", {})
    h2 = hyp.get("H2", {})
    h3 = hyp.get("H3", {})
    h4 = hyp.get("H4", {})
    rob = hyp.get("robustness", {})
    fig_names = ["f1_convergence.png", "f2_reduced_strategy.png", "f3_surface.png",
                 "f4_interaction.png", "f5_exploitability.png", "f6_asymmetry.png",
                 "f7_engine_validation.png", "f8_play_length.png"]
    figs = {n: _b64(figdir / n) for n in fig_names if (figdir / n).exists()}
    fallback = repdir / "explorer_fallback.png"

    def img(name, alt, caption):
        if name not in figs:
            return ""
        return (f'<figure><img alt="{alt}" src="data:image/png;base64,{figs[name]}">'
                f'<figcaption>{caption}</figcaption></figure>')

    h1_line = (f"H1 interaction I = {_fmt(h1.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h1.get('ci_lo'))}, {_fmt(h1.get('ci_hi'))}]; decision: "
               f"{h1.get('decision', 'n/a')}.")
    h2_line = (f"H2 interior lambda* at {h2.get('interior_count', 'n/a')} of 9 interior c; "
               f"at least one + to - reversal at {h2.get('reversal_count', 'n/a')} c; "
               f"decision: {h2.get('decision', 'n/a')}.")
    h3_line = (f"H3 pooled D = {_fmt(h3.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h3.get('ci_lo'))}, {_fmt(h3.get('ci_hi'))}], "
               f"{h3.get('dropped_corners', 0)} one-sided corner(s) dropped; "
               f"{h3.get('decision', 'exploratory')}.")
    h4_line = (f"H4 point gap {_fmt(h4.get('statistic'))} mb, 95% CI "
               f"[{_fmt(h4.get('ci_lo'))}, {_fmt(h4.get('ci_hi'))}], "
               f"|c_g - c_abs| = {_fmt(h4.get('abs_c_gap'), 3)}; "
               f"{h4.get('decision', 'descriptive')}.")
    lb = profile.get("exploitability_lower_bound_mb", 0.0)
    cap = 100.0 * profile.get("cap_mass", 0.0)
    if gate:
        gate_line = ("passed" if gate.get("passed") else
                     "FAILED: " + "; ".join(gate.get("failures", [])))
    else:
        gate_line = "not recorded"
    gates = gate.get("gates", {})
    g1 = gates.get("G1", {})
    g2 = gates.get("G2", {})
    g3 = gates.get("G3", {})
    gate_values = (
        f"G1 all-draw cells: {len(g1.get('all_draw', []))}; "
        f"G2 distinct orderings: {g2.get('n_distinct', 'n/a')} (deadband "
        f"{_fmt(g2.get('deadband_mb'), 0)} mb); "
        f"G3 premium range: {_fmt(g3.get('range_mb'))} mb, sign flip "
        f"{g3.get('sign_flip', 'n/a')}"
    )
    rob_rows = "".join(
        f"<tr><td>{k}</td><td>{v.get('check')}</td><td>{v.get('comparison')}</td>"
        f"<td>{v.get('agree')}</td></tr>"
        for k, v in rob.items()
    )
    per_c = h3.get("per_c", [])
    cost_rows = "".join(
        f"<tr><td>{_fmt(r.get('c'))}</td><td>{_fmt(r.get('lambda_star'), 1)}</td>"
        f"<td>{_fmt(r.get('delta'), 1)}</td><td>{_fmt(r.get('D_mb'))}</td>"
        f"<td>{'yes' if r.get('one_sided') else 'no'}</td></tr>"
        for r in per_c
    )
    cells = h1.get("cells", {})
    cell_rows = "".join(
        f"<tr><td>{k}</td><td>{_fmt(v)}</td></tr>" for k, v in cells.items()
    )
    br_rows = "".join(
        f"<tr><td>{r['role']}</td><td>{_fmt(r['target_param'])}</td>"
        f"<td>{_fmt(r['br_param'])}</td><td>{_fmt(r['ev_mb'])}</td>"
        f"<td>[{_fmt(r['ev_lo'])}, {_fmt(r['ev_hi'])}]</td></tr>"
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
<h1>What does lying cost in the ruled 52-card game of Cheat, as a function of the liar's
lie rate and the challenger's call probability?</h1>
<p><strong>Mode:</strong> {mode}. <strong>Config digest:</strong> <code>{digest[:16]}…</code>.
<strong>Cells:</strong> {manifest.get('n_cells', 'n/a')} (121 grid cells plus one H4 cell).
<strong>Games/cell:</strong> {config.get('n_blocks')} blocks &times; {config.get('deals_per_block')} deals &times; 2 seats.</p>
<div class="note">
<p>This is the {mode} campaign artifact run. The headline object is the fully crossed 11 x 11
full-game simulation. The challenger is a <strong>behavioural opponent</strong> that calls with
a fixed probability <code>c</code>; it has no belief, no posterior and no learning. No claim is
made about a rational challenger, an optimal call probability, or an equilibrium of the
challenge decision.</p>
<p>The CFR+ arm is exploratory and secondary. Its number is <strong>exploitable by at least
{_fmt(lb)} mb/game</strong>, a feasible-deviation gain and a lower bound. No ε-Nash certificate,
no equilibrium, no perfect-recall claim and no convergence guarantee is made.</p>
<p>The 177,060-information-set game is an acknowledged abstraction of the ruled game: it uses a
9-card deck and forgets the public-reveal ledger. No number here bounds the 52-card game's
exploitability, value or lie rate from above.</p>
</div>

<h2>Headline results</h2>
<p>{h1_line}</p>
<p>{h2_line}</p>
<p>{h3_line}</p>
<p>Secondary exploratory arm: {h4_line}</p>
<p>CFR average-profile cap mass {cap:.1f}% at the {config.get('max_plays')}-play cap; play-length
mean {_fmt(profile.get('play_length', {}).get('mean'), 1)}, median
{_fmt(profile.get('play_length', {}).get('median'), 1)}, p90
{_fmt(profile.get('play_length', {}).get('p90'), 1)} plays.</p>

<h2>The four H1 cells</h2>
<table><thead><tr><th>cell</th><th>EV (mb/game)</th></tr></thead><tbody>{cell_rows}</tbody></table>
{img('f3_surface.png', 'Liar EV over the lie-rate and call-probability surface',
     'The liar EV over the fully crossed 11 x 11 grid, 20,000 games per cell on shared deals; hatched cells have a 95% CI covering 0. The x marks the CFR projection, a reference point only.')}
{img('f4_interaction.png', 'Value of lying relative to honesty',
     'P_lambda(c) = EV(lambda,c) - EV(0,c) for all 11 lie rates; the ribbon is the 95% paired block-bootstrap band at lambda = 1 and the orange points mark the four H1 cells.')}

<h2>Cost of deviating in lie rate</h2>
<table><thead><tr><th>c</th><th>lambda* (training)</th><th>delta</th><th>D(c) mb (0.2 rescaled)</th>
<th>one-sided</th></tr></thead><tbody>{cost_rows}</tbody></table>
{img('f6_asymmetry.png', 'One-sided cost of over-lying from the honest corner',
     'D(c) = 2000 x [EV(0,c) - EV(0.1,c)] in mb/game (1000 mb = 1 game): the corner statistic rescaled to the 0.2 reference change. It is not the one-step cost; the actual one-step loss from lambda* = 0 to 0.1 is D/2 = 1000 x [EV(0,c) - EV(0.1,c)]. All 11 c levels have a corner optimum, so the two-sided over/under contrast is undefined and no c is pooled. Points are means over n = 50 evaluation blocks (10,000 games per cell); bands are 95% paired block-bootstrap intervals (10,000 resamples), and every band excludes zero.')}

<h2>Secondary CFR+ arm</h2>
<table><thead><tr><th>strategy</th><th>achieved iteration</th><th>G (mb)</th>
<th>exploitability lower bound G/2 (mb)</th></tr></thead><tbody>{conv_rows}</tbody></table>
{img('f1_convergence.png', 'Feasible deviation gain over iterations',
     'Feasible-deviation gain G in mb/game at the achieved checkpoints for the average and current strategies. The solve is deterministic (12 enumerated deals, 2,500 iterations; no sampling interval). The dotted T^-1/2 line is a visual reference only, not a claimed convergence rate.')}
{img('f2_reduced_strategy.png', 'Reduced profile by class',
     'Average-profile lie choice by rank and challenge probability by information-set class on the 9-card abstraction. Probabilities are exact for the computed profile (deterministic solve; no sampling interval).')}

<h2>Best responses within the 121-policy class</h2>
<table><thead><tr><th>role</th><th>target</th><th>best parameter</th><th>EV mb</th><th>95% CI</th></tr></thead><tbody>{br_rows}</tbody></table>
{img('f5_exploitability.png', 'In-class best-response payoff',
     'Both directions are read off the full 121-cell grid (121 cells x 20,000 games per cell; no extra games). The selected cell has its own 95% paired block-bootstrap interval shown, not an interval for the argmax. They are best responses within the 121-policy class P, hence lower bounds on true exploitability; the selected cell is selection-biased.')}

<h2>Robustness</h2>
<table><thead><tr><th>check</th><th>what</th><th>comparison</th><th>agrees</th></tr></thead><tbody>{rob_rows}</tbody></table>

<h2>Engine validation and play length</h2>
{img('f7_engine_validation.png', 'Engine validation',
     'Exact tree value versus sampled value for uniform, average and current profiles on the reduced game (5,000 sampled games per profile, seed 777); error bars are one standard error.')}
{img('f8_play_length.png', 'Per-cell play length and cap mass',
     'Left: per-cell mean play length (plays per game) for all 121 full-game grid cells, 20,000 games per cell, cap 200 plays; points are cells and the line is the unweighted mean of the 11 lie rates at each c. Right: mean cap mass (fraction of games reaching the 200-play cap) over the same 11 cells per c. Both are descriptive properties of the rule variant: no confidence interval is estimated, and no cell is gated or filtered.')}

<h2>Degeneracy gate</h2>
<p>Preregistered G1-G3: {gate_line}.</p>
<p>{gate_values}.</p>

<h2>Threats to validity</h2>
<ul>
<li>The challenger is behavioural: it calls with a fixed probability and ignores the claim size, the pile, its hand and the history. The study says nothing about counting, adaptive, Bayesian or rational challengers, and no equilibrium is computed.</li>
<li>The reduced game is an abstraction (9 cards, 4/5 deal, forgotten public reveals). It is not the ruled 52-card game, and the CFR number is a lower bound only.</li>
<li>The penalty card and the play cap are rule additions; both are disclosed, and their cost is measured by the robustness battery.</li>
<li>The best-response operator is restricted to the 121-policy class; it is an approximate exploiter and a lower bound.</li>
<li>No human play data are used; all policies are constructed.</li>
</ul>

<h2>Reproducibility</h2>
<p>Commands: <code>make setup</code>, <code>make test</code>, <code>make smoke</code>,
<code>make gate</code>, <code>make full</code>, <code>make verify</code>. Summaries and figures
are produced only by code from the committed seeds and config digest; the manifest records the
digest, versions, timings and the preregistration commit. An interactive explorer is at
<a href="explorer.html">explorer.html</a>.</p>
<p>Pilot sigma_d {_fmt(pilot.get('sigma_d'), 4)}; recommended n {pilot.get('n_recommended')};
single-contrast MDE {_fmt(pilot.get('mde_mb'))} mb/game; projected interaction MDE
{_fmt(pilot.get('interaction_mde_mb'))} mb/game; achieved interaction MDE
{_fmt(h1.get('achieved_mde_mb'))} mb/game (SE {_fmt(h1.get('achieved_se_mb'))} mb/game).</p>
</body></html>
"""
    (repdir / "index.html").write_text(html)

    # Explorer -----------------------------------------------------------
    lams = list(LAMBDAS)
    cs = list(C_GRID)
    ev = [[0.0] * len(cs) for _ in lams]
    capm = [[0.0] * len(cs) for _ in lams]
    creal = [[0.0] * len(cs) for _ in lams]
    for r in surface:
        if r["lambda_source"] != "grid":
            continue
        lam = round(float(r["lambda_param"]), 3)
        c = round(float(r["c"]), 3)
        if lam not in lams or c not in cs:
            continue
        i, j = lams.index(lam), cs.index(c)
        ev[i][j] = float(r["ev_mb"])
        capm[i][j] = float(r["cap_mass"])
        creal[i][j] = float(r["c_realised"])
    star = {f"{c:.1f}": r["lambda_star"] for c, r in
            ((float(x["c"]), x) for x in h2.get("per_c", []))}
    payload = {"ev": ev, "cap": capm, "c_real": creal, "lambda": lams, "c": cs,
               "lambda_star": star, "lambda_abs": profile.get("lambda_abs_pooled", 0.0),
               "c_abs": profile.get("c_abs", 0.0)}
    fb = _b64(fallback) if fallback.exists() else ""
    explorer = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cheat lie-rate and call-probability explorer</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222}}
label{{display:block;margin:.8rem 0 .2rem}} input[type=range]{{width:100%}}
output{{font-variant-numeric:tabular-nums;font-weight:600}}
.card{{border:1px solid #ddd;border-radius:6px;padding:1rem;margin:1rem 0}}
.val{{font-size:1.6rem;font-weight:650}}
</style></head><body>
<h1>Lie-rate and call-probability explorer</h1>
<p>Interactive view of the measured full-game surface. The static fallback is committed as
<code>explorer_fallback.png</code>.</p>
<div class="card">
<label for="lam">Conditional lie rate lambda_param: <output id="lamv">0.10</output></label>
<input id="lam" type="range" min="0" max="1" step="0.02" value="0.10">
<label for="c">Challenger call probability c: <output id="cv">0.50</output></label>
<input id="c" type="range" min="0" max="1" step="0.02" value="0.50">
<p>EV/game: <span class="val" id="ev">–</span> mb</p>
<p>Realised call frequency: <span id="cr">–</span> &nbsp; Cap mass: <span id="cap">–</span></p>
<p>Distance to lambda*(c) at the nearest grid c: <span id="dist">–</span></p>
</div>
<div class="card"><img alt="Static fallback contour of the EV surface" style="max-width:100%"
src="data:image/png;base64,{fb}"></div>
<script>
const D = {json.dumps(payload)};
const lam = document.getElementById('lam'), cc = document.getElementById('c');
function interp(grid, l, c){{
  const L=D.lambda, C=D.c;
  let i=0; while(i<L.length-2 && L[i+1]<l) i++;
  let j=0; while(j<C.length-2 && C[j+1]<c) j++;
  const fx=(l-L[i])/(L[i+1]-L[i]), fy=(c-C[j])/(C[j+1]-C[j]);
  const a=grid[i][j]*(1-fx)+grid[i+1][j]*fx;
  const b=grid[i][j+1]*(1-fx)+grid[i+1][j+1]*fx;
  return a*(1-fy)+b*fy;
}}
function nearestC(c){{ let b=D.c[0]; for(const x of D.c) if(Math.abs(x-c)<Math.abs(b-c)) b=x; return b; }}
function draw(){{
  const l=parseFloat(lam.value), c=parseFloat(cc.value);
  document.getElementById('lamv').textContent=l.toFixed(2);
  document.getElementById('cv').textContent=c.toFixed(2);
  document.getElementById('ev').textContent=interp(D.ev,l,c).toFixed(1);
  document.getElementById('cr').textContent=(100*interp(D.c_real,l,c)).toFixed(1)+'%';
  document.getElementById('cap').textContent=(100*interp(D.cap,l,c)).toFixed(1)+'%';
  const cg=nearestC(c), s=D.lambda_star[cg.toFixed(1)];
  document.getElementById('dist').textContent=(s===undefined)?'n/a':Math.abs(l-s).toFixed(2);
}}
for(const el of [lam,cc]) el.addEventListener('input', draw);
draw();
</script></body></html>
"""
    (repdir / "explorer.html").write_text(explorer)
