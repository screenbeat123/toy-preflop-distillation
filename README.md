# Exploit distillation: a small network that imitates a node-locked solver

A heads-up preflop toy in which a **CFR+ solver computes exploitative strategies** against
synthetic opponent populations (node locks), and a **3.6k-parameter network learns to reproduce
them** from cheap inputs: the GTO solution, a one-pass EV estimate and the population's frequencies.

Everything is computed from scratch — equity table, solver, populations, labels, training —
and reproducible with one command. No third-party solver output, hand histories or player data.

![Viewer](docs/viewer.png)

Open [`viewer.html`](viewer.html) in a browser to explore every test profile, stack and spot.

## Results

All numbers are on the **8 test profiles**, which were never used to fit or to choose anything.
"EV lost" is per hand dealt, against the solved BB, averaged over profiles and stacks.

| Hero strategy | EV lost vs the solver | Exploit captured |
|---|---:|---:|
| Playing GTO (ignores the population) | 15.59 bb/100 | 0 % |
| One-pass engine: argmax of GTO-with-locks EVs | 3.69 bb/100 | 76.3 % |
| **Network** (stacks it was trained on) | **0.07 bb/100** | **99.5 %** |
| **Network at 9 bb** (stack never trained; GTO loses 16.83 there) | **0.05 bb/100** | **99.7 %** |

Exploit captured = 1 − loss / loss of playing GTO.

| Test profile | GTO | Engine | Network | Captured |
|---|---:|---:|---:|---:|
| Calling station | 22.93 | 0.49 | 0.024 | 99.9 % |
| Nit | 32.54 | 10.17 | 0.040 | 99.9 % |
| Jam-happy | 2.30 | 0.45 | 0.144 | 93.7 % |
| Near-GTO | 2.88 | 0.78 | 0.116 | 96.0 % |
| Random A / B / C / D | 11.1 / 16.9 / 23.6 / 12.6 | 3.8 / 2.7 / 4.7 / 6.5 | 0.085 / 0.076 / 0.016 / 0.078 | 99.2–99.9 % |

<sub>bb/100, trained stacks 8, 10–20 bb.</sub>

Where the exploit is large (calling station, nit) the network recovers almost all of it. Where there is
little to gain (2–3 bb/100 against jam-happy and near-GTO pools) the remaining 0.1–0.15 bb/100 is a larger share.

Aggregated action frequencies per spot (largest error in percentage points, mean / worst over test profiles and trained stacks):

| Spot | Reached in | Mean error | Worst |
|---|---:|---:|---:|
| SB first in | 100 % of hands | 1.3 pp | 6.6 pp |
| SB vs jam after limp | ~8 % | 0.3 pp | 1.1 pp |
| SB vs 3-bet jam | ~7 % | < 0.1 pp | 0.8 pp |
| SB vs iso after limp | ~4 % | 4.6 pp | 23.7 pp |

**Known weak spot — SB vs iso.** This decision depends on how the *free* BB re-adapts its iso range to the
hero's new limping range. Nothing in the inputs describes that adaptation (the engine estimate keeps the
BB at GTO there), so the network has to guess it from the population numbers. It is the least accurate
spot, but rare enough that the EV cost stays small. A fix would need a cheap estimate of the adapted
range as an input.

## Pipeline

```
equity table (169 x 169, Monte Carlo, validated)        src/build_equity.py, src/equity.c
        |
GTO solve per stack 8..20 bb (CFR+, validated vs LP)      src/game.py, src/check_solver.py
        |
populations = BB node locks  ->  locked re-solve          src/population.py, src/generate_data.py
        |                         = training labels
features: GTO mix and EVs, one-pass "engine" EVs,
population stats, hand, stack, pot                         src/train.py
        |
network: tanh(96) + linear skip -> softmax over legal actions
        |
evaluation on held-out profiles and a held-out stack;
targeted 9 bb repair behind a safety gate                  src/repair.py
        |
viewer.html                                                src/export_viewer.py
```

### 1. Equity table
Monte Carlo all-in equity for every pair of the 169 preflop classes, stratified over all
card-compatible combo pairs (200k boards per class pair), plus blocker weights
(number of compatible combo pairs). The C 7-card evaluator is checked against the independent
[`treys`](https://github.com/ihendley/treys) library on 100,000 random showdowns (0 disagreements),
against exact 7-card category frequencies, and selected matchups are checked against exact
enumeration of every board (e.g. AA vs KK: 81.946 % exact).

### 2. Game and solver
Heads-up, chip EV, no ante, effective stack 8–20 bb, SB = button.

```
SB: fold | limp | raise to 2bb | jam
  limp -> BB: check (flop) | iso to 4bb | jam
            iso -> SB: fold | call (flop) | jam -> BB: fold | call
            jam -> SB: fold | call
  2bb  -> BB: fold | call (flop) | jam -> SB: fold | call
  jam  -> BB: fold | call
```

Postflop is **not** played. A flop is settled by an equity-realisation model: the SB (in position)
gets `e*1.0 / (e*1.0 + (1-e)*0.85)` of the pot, where `e` is its all-in equity.
The solver is vectorised CFR+ (alternating updates, linear averaging) over the 169 classes with
card-removal weights; node locks fix a player's strategy at chosen nodes.

Validation: on the jam/fold sub-game, CFR+ agrees with an exact linear program
(scipy/HiGHS) on game value and push frequency at 5, 10, 15 and 20 bb (e.g. 10 bb: SB pushes 58.3 %).
On the full tree, exploitability falls to ~1e-5 bb/hand after 2,000 iterations (about 2 s per solve);
all 572 locked solves used for training and testing end below 0.00003 bb/hand.

### 3. Populations as node locks
A population is three numbers, as an MDA tool would show them:
how often the BB calls a jam (as a multiple of GTO), and how often it folds / jams facing a 2bb open.
They become threshold ranges (ordered by equity vs a random hand — a deliberately imperfect pool)
locked at `bb_vs_jam` and `bb_vs_2bb`. The BB stays **free** after a limp and facing a re-jam, so the
hero's exploit is a genuine re-solve, not a lookup: the free BB adapts to the hero's new ranges.

44 profiles: 30 train, 6 validation (checkpoint choice), 8 test (4 named: calling station, nit,
jam-happy, near-GTO; 4 random). Test profiles are never used for fitting or selection.

### 4. Network
The same shape as the private viewer this project is based on:

```
x / scale -> h = tanh(x W + b)  (96 units) -> score = h.v + x.skip -> softmax over legal actions
```

One shared set of 3,587 weights for every hand, action, spot, stack and profile.
35 inputs per (hand, action): GTO EV gap and mix, the one-pass engine's EV change and gap
(GTO everywhere except the locked nodes), action and spot one-hots, action x SPR, hand shape,
stack/pot logs, the population's four frequencies, and equity vs random / vs the population's
call and jam ranges. Trained with weighted cross-entropy against the solver's mixes
(weights = combos x probability that the hand reaches the spot), Adam, 40k steps, checkpoint
chosen on validation profiles.

### 5. Metrics
- **EV lost vs the solver** (bb/hand, shown as bb/100): replace the hero's strategy at every hero node
  and play the whole hand against the solved BB (locked nodes plus its adapted free nodes).
  Baselines: playing GTO, and the argmax of the one-pass engine.
- **Exploit captured** = 1 − loss(network) / loss(GTO).
- **maxPP**: largest error in an aggregated action frequency of a spot, in percentage points.

## The 9 bb experiment

The original project had a generalisation failure: trained on 8 and 10 bb but not 9 bb, its network
under-predicted the SB's limp at 9 bb (about 10 % against the solver's 25 %). It was fixed with a targeted
repair. This toy re-runs both steps.

**1. Holding out 9 bb.** The shipped model never saw 9 bb. On test profiles at 9 bb it loses 0.05 bb/100
and captures 99.7 % of the exploit; mean root error is 1.50 pp vs 1.34 pp on trained stacks.
**The failure did not reproduce here.** The clearest 9 bb miss is the onset of limping against the jam-happy
pool: the solver starts limping at 9 bb (0 % at 8 bb, 7.1 % at 9 bb, 17 % at 10 bb) and the network gives 4.8 %.
A likely reason: every input is computed at the target stack itself (its own GTO solve and engine EVs),
so the network interpolates between neighbours instead of extrapolating.

**2. The repair recipe anyway.** New solver labels at 9 bb for the *training* profiles only; the base
model's own predictions on every other stack as distillation targets (no solver labels used for fitting
there), with 4x weight on the neighbouring 8 and 10 bb; ridge to the base weights; checkpoints every
1,000 steps behind a safety gate:

- stage 1: preserved root decisions may move by at most 0.5 pp (mean 0.15 pp) vs the base model;
- stage 2, only if stage 1 has no candidate: at most 1 pp, and no preserved decision may move more than
  0.25 pp further from its solver label.

**Result: `NO_SAFE_CANDIDATE` — the base model is shipped.** The best candidate halved the 9 bb error on
its own training profiles (root error 0.82 → 0.40 pp) but moved a preserved 8 bb decision by 0.94 pp,
away from the solver. Under the original project's looser acceptance (≤ 1 pp) it would have passed.
The test profiles show the gate was right:

| Candidate vs base model, test profiles | Base | Candidate |
|---|---:|---:|
| 9 bb: mean root error | 1.505 pp | 1.506 pp |
| 9 bb: EV lost | 0.048 bb/100 | 0.043 bb/100 |
| other stacks: mean root error | 1.34 pp | 1.39 pp |

The repair mostly fitted the profiles it saw. Most of the remaining 9 bb error on new profiles is the same
profile-generalisation error the model shows on every stack, not a 9 bb problem.

Development history, for the record: three earlier repair runs (on a data version with a reach-weighting
bug, since fixed) were also rejected by the gate, always over 8 bb; neighbour weighting was added after
them. Stage 2 was added after the first two runs and before its first evaluation. No threshold was changed
after seeing its results.

## Limitations

- A toy: heads-up, chip EV, no ICM, no ante, four bet sizes, postflop replaced by an
  equity-realisation model with fixed factors. Numbers say nothing about real poker strategy.
- Populations are synthetic threshold ranges on two nodes; real pools are messier.
- The solver is fast here (~2 s), so the network buys little speed in this toy. The point is the
  method: in real trees a node-locked solve takes minutes to hours, the network answers instantly.
- Results are for one seed. Frequencies on rare spots are noisy even when EV is fine.

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py          # about 19 minutes on 2 CPU cores; needs gcc for src/equity.c
```

Seeds are fixed; two runs on the same machine produced identical results.
Outputs: `data/equity.npz` and validation reports, `out/model_base.json` (shipped model),
`out/model_repair_candidate.json` (rejected repair, kept for the record), `out/results.json`,
`viewer.html`.

## Layout

```
src/equity.c            7-card evaluator, Monte Carlo and exact class equities
src/build_equity.py     equity table + validation
src/game.py             game tree, CFR+ with locks, best response, action EVs
src/check_solver.py     CFR+ vs linear program, convergence
src/population.py       synthetic populations as BB node locks
src/generate_data.py    GTO and locked solves for all stacks and profiles
src/train.py            features, network, training, evaluation
src/repair.py           targeted 9 bb repair with old-policy distillation and a safety gate
src/export_viewer.py    builds viewer.html from src/viewer_template.html
```

## How this was built

The method — network shape, input style, and the repair recipe with old-policy distillation and a
safety gate — comes from my earlier private project, a preflop viewer trained on node-locked solver
output. This repository re-creates that method on a game small enough to compute and publish entirely
from scratch.

## License

MIT — see [LICENSE](LICENSE).
