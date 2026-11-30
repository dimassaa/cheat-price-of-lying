# Improvements and deferred minors

Tracked, never gitignored. Each item is a real deferral, not a silent drop.

1. **Smoke sample size.** SPEC 4.5 fixes 100 games/cell. Phase A uses 200
   (10 blocks x 10 deals x 2 seats) so the advisory three-predicate gate is not
   pure noise. The same code path, seeds and estimators are used; only n, the
   reduced cap and the iteration count differ. Recorded in `docs/method.md`.
2. **RB2 disagreement in the smoke.** With the penalty off and a 30-play cap on
   a 200-game/cell subsample, the sign of `I` flips relative to the main grid.
   This is a small-sample robustness result and is reported as disagree, not
   hidden. The full run uses 5,000 games/cell.
3. **Monotone smoke surface.** The asymmetric profile (liar never challenges,
   challenger never electively lies) makes a lie pure downside, so the smoke's
   optimal lie rate is the honest corner at every c. H2 is a null and H3's
   interior c levels are all corner-dropped. This is a substantive design
   consequence, not a bug; if the controller wants an interior optimum the role
   definition must change and the spec must be revised.
4. **G2 margin.** The authoritative gate passes G2 with three signatures that
   differ only in trailing deadbanded zeros (the surface saturates at high c).
   The predicate is preregistered and was not tuned; the narrow margin is
   disclosed in `docs/results.md`.
5. **Gate pilot is not archived as CSV.** `artifacts/gate.json` stores the
   per-predicate evidence (signatures, premium, decisive fraction), but the
   121 x 10,000-cell gate-pilot surface itself is not written to disk. Adding it
   would cost about 1 MB per run and is deferred.
6. **RB1 scope.** RB1 reruns the four H1 cells, not the whole surface; the
   directional check is reported with that scope stated.
7. **RB4 sample.** The 2,000-game subsample per cell is split over two blocks in
   the smoke; the full run keeps the spec's 2,000 games/cell.
8. **Figure f5 label.** The in-class best-response bars are best payoffs within
   the 121-policy class; the exact lower-bound gain against a named target needs
   the target's profile value and is reported descriptively.
9. **Deal split.** The spec mentions a seed-derived permutation for the
   train/evaluation split while also naming block ids 0-49 and 50-99. The
   implementation uses the ids directly; the permutation wording should be
   reconciled in a future spec revision.
10. **Posterior rejection note.** The revision-5 posterior formula is retained
    only in `docs/method.md` and SPEC 3.4 as the documented rejected alternative.
    No code, test, digest field or measured path carries it.
11. **Gate-pilot wall time.** The 121 x 10,000-cell gate pilot takes about 64 s
    on 2 workers, not the 5-10 s the spec's 45 us/game assumption predicts. The
    Python/numpy simulator costs closer to 0.2-1 ms per game at these block
    sizes. The full-run budget still fits 900 s, but the 45/150 us rows in
    SPEC 4.4 are optimistic and should be re-measured before publication.
12. **Full-run budget not measured.** `make full` was not run in Phase A. The
    gate, sigma_d and interaction MDE all pass their preregistered criteria, but
    the measured 900 s wall is an extrapolation until the owner runs it.
    **Resolved in Phase C:** the campaign ran in 470.07 s on 12 workers; the
    stage timings are in `docs/results.md` and `artifacts/manifest.json`.
13. **`play_length.csv` grid histogram is incomplete.** The full-game grid
    records play lengths up to 200, but the committed `_play_length_rows` binned
    them with `cfg.max_plays = 16` (the reduced-game cap), so games longer than
    16 plays fell outside the histogram and only 3 games were counted. The
    per-cell `play_length_*` columns in `surface.csv` are correct and are the
    values quoted in the docs. **Resolved in the figure** (f8 plots the
    per-cell means from `surface.csv`) **and in the code** (`_play_length_rows`
    now bins each source with its own cap). The committed CSV itself remains
    the stale Phase-C file until the next full run regenerates it; no EV or
    hypothesis number depends on it.
14. **Report and figure captions need regeneration.** `reports/index.html`
    still carries the driver's sentence "This is a Phase A artifact run" when
    `mode = full`, and `f6_asymmetry.png` is titled "over-lying minus
    under-lying" although every plotted number is the one-sided corner cost
    `D = 2000 * C(0.1)` (the two-sided contrast is undefined). **Resolved in
    the docs pass:** the driver string now names the actual `mode`, f6 is
    titled and captioned as the one-sided cost it plots, and f8 is captioned
    with n, units and the absence of intervals. `make report` was rerun; the
    numeric content is unchanged.
15. **Manifest `max_plays` is the reduced-game cap.** The field is 16 while the
    full game's R11 cap is 200 (in the config digest as `full.max_plays`). A
    reader could mistake it for the full-game cap. **Resolved in the final
    review pass:** the manifest now carries an explicit `full_max_plays = 200`
    alongside `max_plays`, and the generator writes it on every run.

## Final-review dispositions (2026-11-30)

The independent final review (`final-cheat.md`) raised C1, I1-I3 and M1-M6.
Addressed in this pass: the H3 wording now separates the actual one-step cost
from the 0.2-rescaled `D`; the achieved interaction SE/MDE (11.13/31.2 mb)
sits beside the pilot projection; `h1_blocks.csv` and the four-cell seed rerun
make H1 reproducible through `make verify`; the false `convergence.csv`
byte-identical claim is removed; CI runs `verify` on the smoke artifacts; f1,
f2, f5 and f7 captions carry n and interval meaning; the scope wording says
"measured policy family" and "runs CFR+ on the abstraction"; the prose lint
needs a preceding negation and has a negative test.

Residual, deliberate deferrals:

16. **G2 remains a narrow screen.** It passes with exactly three ordering
    signatures that differ only in trailing deadbanded zeros. This is disclosed
    in `docs/results.md` and is not evidence for H1; the preregistered predicate
    was not tuned.
17. **The committed `play_length.csv` is stale.** The generator is fixed, but
    the committed file cannot be regenerated without another full campaign; f8
    and every hypothesis use the correct per-cell values instead.
18. **The committed smoke manifest is archival.** It records `git_commit =
    7565d29` and `prereg_commit = 09a1749`, while the full campaign is
    `4dc317b`; it is labelled as an archival Phase-A run in the prose rather
    than rewritten, because rewriting provenance would be worse than disclosing
    it.
