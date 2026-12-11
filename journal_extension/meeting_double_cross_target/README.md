# Double pendulum: stored inputs reused for another target (11 Dec 2026)

Can the control snippets stored for one target reach a different target
without new demonstrations? This study keeps a stored library and changes
only the target-dependent progress function V.

## What is kept and what changes

Kept, read from `../meeting_double_nmpc_rk4` and never modified: the stored
snippets (223 for up-up, 152 for down-down), the stored states (the anchors
and their eight passive shifts: 2,007 and 1,368 states), the support test,
the landing condition, the executor, the 500 initial states and the
exploration draws.

Changed: the progress function V (the target band, its midpoint E_* where an
action stops, and the target box). At every stored state each stored snippet
is replayed, the one that moves the energy furthest toward the new band is
kept, and its support is tested as in `../meeting_double_nmpc_rk4`. No
demonstration is added, no input is computed, and the online policy is
unchanged. One rule differs from the construction there: the unshifted
anchors are reassigned too, because under a new target a snippet need not
make progress at its own demonstrated state (`--own0` keeps the original
rule; see "Stored pairs" below).

## Results (500 paired initial states, horizon 10,000 s, kappa = 1, N_T = 8)

Successes of the four policies, and restricted mean reaching time (s) of the
two policies with exploration. The last two rows are the libraries of
`../meeting_double_nmpc_rk4` on their own targets.

| stored inputs | target | assignments N_T = 0 / 8 | D | D+E | D+T | D+E+T | time D+E | time D+E+T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| up-up (223) | down-down | 221 / 1987 | 26 | 500 | 147 | 500 | 617 | 113 |
| down-down (152) | up-up | 152 / 1359 | 329 | 500 | 394 | 500 | 358 | 128 |
| both (375) | q = (0, pi), 2g = 19.62 J | 375 / 3375 | 381 | 500 | 457 | 500 | 297 | 143 |
| both (375) | q = (pi, 0), 4g = 39.24 J | 375 / 3375 | 386 | 500 | 447 | 500 | 228 | 161 |
| both (375) | up-up | 375 / 3374 | not run | 500 | not run | 500 | 190 | 104 |
| both (375) | down-down | 372 / 3349 | not run | 500 | not run | 500 | 218 | 40 |
| own, up-up (223) | up-up | 223 / 2007 | 344 | 500 | 395 | 500 | 412 | 116 |
| own, down-down (152) | down-down | 152 / 1252 | 222 | 500 | 356 | 500 | 474 | 89 |

![Swapped libraries: the four policies](figures/cross_target_swap.png)

The two mixed equilibria are targets that no demonstration aims at: the same
box (0.20 rad around the equilibrium) and band (0.20 J around its energy) as
the other two targets.

![Pooled library on the two mixed equilibria](figures/cross_target_pooled.png)

In all 10,000 trials no action increases V, none starts outside its support,
and the path energy never exceeds 90 J, the largest initial energy.

What the numbers say:

1. The stored inputs carry over. With exploration every trial reaches the new
   target, in times close to those of the target's own demonstrations.
2. The reassigned libraries cover every energy level outside the new band
   (0.42 to 107 J for down-down from the up-up inputs; 0.04 to 58.64 J and
   59.08 to 99.6 J for up-up from the down-down inputs). 629 of the 1,359
   assignments for up-up raise the energy, although all 152 down-down
   snippets were stored because they lower it at their demonstrated states:
   the same input does opposite work at another phase of the motion.
3. Without exploration the result depends on where the stored states lie.
   For down-down with the up-up inputs, D reaches the target in 26 trials:
   155 trials never activate a primitive, and 319 start a chain and stop at
   low energy (median final energy 10.6 J, quartiles 7.9 and 13.6 J). The
   up-up library has 6 of its 221 unshifted states below 5 J; the down-down
   library has 23 of 152.
4. Reaching times are not a like-for-like comparison of demonstrations,
   because of the rule difference stated above (reassigned unshifted
   anchors), and the pooled library is larger.

## Stored pairs do not carry over (construction only, `--own0`)

If each snippet stays at its own demonstrated state, the stored assignment is
judged under the new V as it is. For down-down, 153 of the 223 up-up
assignments still decrease V; they cover 54.8 to 107.4 J and nothing below.
For up-up, 82 of the 152 down-down assignments still decrease V; they cover
59.08 to 97.1 J, nothing below the band. The two tasks agree on the direction
of progress only on those energies. No trials were run for this variant.

## Code and checks

`make_sources.py` writes `benchmark.py`, `construct.py`, `execute.py` and
`execute_tol.py` as patched copies of the files of
`../meeting_double_nmpc_rk4`; each replacement must match exactly once, so the
list in that file is the whole difference (targets as a table,
`construct_cross`, the path of the initial states).

- `construct.py up up --own0` and `construct.py down down --own0` rebuild the
  eight library files of `../meeting_double_nmpc_rk4/reuse` bit for bit.
- `check_executor.py`: 48 stored trials of `../meeting_double_nmpc_rk4` are
  reproduced bit for bit (`check_executor.json`).
- One of the 4,000 swap trials stalled (down-down inputs, up-up target, D,
  trial 275). An action brought the energy to the band midpoint, the
  bisection of the stop rule returned a state whose computed energy was
  7e-15 J above E_*, the stop was not recognised, and the loop then advanced
  by about 3e-17 s per iteration. This is a floating-point corner of the
  executor of `../meeting_double_nmpc_rk4`, which did not occur in its 6,000
  trials. The trial was rerun with `execute_tol.py`, which tests
  `side*(E_* - H) <= 1e-12` instead of `<= 0`; it stops at E_* at 295.3 s and
  enters the target at 452.5 s. The other 3,999 swap trials use `execute.py`.
  The pooled runs use `execute_tol.py` throughout. `check_executor.py tol`:
  the tolerance leaves the same 48 stored trials unchanged bit for bit
  (`check_executor_tol.json`).

## Limits of the test

- One system and one kind of target. V depends on the state only through H
  here (the Reeb graph is an interval). A branched graph, such as the
  rotation branches of the single pendulum, is not tested.
- The reassignment is an offline pass that uses the model (it replays stored
  inputs from stored states), as transport does.
- The support test is the sampled test of `../meeting_double_nmpc_rk4`, not
  a certificate.
- Entry into the target box after the band is reached is by waiting or
  exploration; the library plays no part in it. The energies of the up-up
  target and of the two mixed targets are critical values of H.

## Files

    make_sources.py          patched copies of the code of ../meeting_double_nmpc_rk4
    build_all.sh             all libraries (about 30 min on 14 cores)
    run.py                   trials; pairs given as source:target; --tol
    run_pool.sh              the pooled runs
    summarize.py             summary_500.json, mean_curves_500.npz
    figure.py                figures/cross_target_swap.pdf, cross_target_pooled.pdf
    libraries/<source>_to_<target>/   library files and construction.json
    summary_500.json         per policy: successes, reaching times, checks
    figures/curves_*.npz     the curves the two figures draw

The 10,000 per-trial files (`results/`, about 640 MB) are not stored here.
`summary_500.json`, `mean_curves_500.npz` and `figures/curves_*.npz` hold what
the table and the figures use, and `figure.py` redraws the figures from them.
To recompute the trials (about two hours on 14 cores):

    python make_sources.py
    python run.py up:down down:up        # trial 275 of down:up, D does not terminate: stop it, then
    python run.py down:up --arms D --first 275 --last 276 --tol
    ./run_pool.sh
    python summarize.py
    python figure.py cross_target_swap down:up up:down
    python figure.py cross_target_pooled pool:mid2 pool:mid4

`./build_all.sh` rebuilds the libraries first if wanted. Set `PYTHON` to
choose the interpreter of the shell scripts.

Libraries also built but not run: `up_to_mid2`, `up_to_mid4`, `down_to_mid2`,
`down_to_mid4` (single-library inputs for the mixed targets; all cover every
energy level outside the band).
