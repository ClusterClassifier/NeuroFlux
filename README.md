# NeuroFlux

**Continual deep Q-learning for sequential channel access in a synthetic cognitive-radio network.**

NeuroFlux studies how a single secondary user can learn channel-access decisions across changing primary-user occupancy regimes while retaining useful behavior from earlier regimes. The system combines a deep Q-network (DQN), active and episodic replay, elastic weight consolidation (EWC), temporal-difference (TD) error change monitoring, and alarm-triggered policy rollback. It is a research prototype evaluated in a controlled simulator. In the internal documents and code it is also called **Neurone V1**.

## Key results

Full system compared with the same system without EWC (mean of 3 training seeds):

| Metric | No EWC | Full NeuroFlux |
| --- | ---: | ---: |
| Final average reward | 708.77 | **913.76** |
| Mean forgetting | 29.19% | **2.47%** |
| Collision rate | 12.29% | **2.15%** |

These results support the use of EWC. They do not show a clear benefit from adaptive EWC scheduling, policy rollback, or episodic replay (see [Component study](#component-study)).

## At a glance

| Item | Implementation |
| --- | --- |
| Environment | One secondary user, eight synthetic channels, one idle action |
| Observation | Five recent SNR and occupancy values per channel; 80 inputs |
| Policy | Feed-forward target-network DQN; 80 → 256 → 256 → 9 |
| Continual learning | Persistent episodic replay and variance-adaptive EWC |
| Change response | Custom ADWIN-style monitor on batch TD error; optional snapshot restoration |
| Core study | Seven sequential occupancy regimes, T1–T7 |
| Main outcomes | Final reward, backward transfer, forgetting, collision rate |
| Stack | Python, PyTorch, NumPy, pandas, SciPy, Matplotlib, Seaborn, Streamlit |

## How it works

### Environment and reward

For channel `c` in task `j`, occupancy is sampled as `x[c,t] ~ Bernoulli(p[c,j])`, with one relatively favorable channel per task. Actions `0`–`7` attempt transmission and action `8` idles.

| Outcome | Reward |
| --- | ---: |
| Clear-channel transmission | +1 |
| Collision | −1 |
| Idle | −0.05 |

The regime names describe illustrative synthetic conditions. The agent receives recent occupancy history directly. This version does not simulate sensing errors, competing secondary users, or physical-layer bit rates.

| Task | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base occupancy range | .20–.40 | .60–.90 | .40–.60 | .05–.20 | .65–.85 | .80–.95 | .01–.10 |

### Learning loop

At each step, NeuroFlux observes recent channel conditions, selects a channel or idle action (Boltzmann exploration in training, greedy in evaluation), receives a reward, and updates its DQN from replay.

| Setting | Value |
| --- | --- |
| Optimizer | Adam, learning rate 0.001 |
| Discount factor | 0.97 |
| Batch size | 64 (51 active + 13 episodic, when available) |
| Target network update | Every 1,000 training steps |
| Active replay buffer | 10,000 transitions |
| Episodic memory | 2,000 high-absolute-TD-error transitions |
| Detector sensitivity | δ = 0.002 |
| Snapshot interval | Every 100 steps |

```text
y      = r + 0.97 (1 − done) max_a′ Q_target(s′, a′)
L_TD   = mean[(y − Q_online(s, a))²]
L_EWC  = (λ_t / 2) Σ_k Σ_i F[k,i] (θ_i − θ*[k,i])²
λ_t    = 4 / [1 + 10 · Var_500(|TD error|)]
```

EWC penalizes changes to parameters estimated to matter to previous tasks. Its coefficient varies with recent TD-error variance. A local background worker estimates diagonal parameter importance from squared Q-value gradients; it is not a deployed edge-computing service.

The detector monitors mean absolute batch TD error. An alarm may restore the latest policy snapshot and triggers the configured memory, importance-estimation, and exploration resets.

## Setup

Use Python 3.10 or newer, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install numpy pandas scipy "torch>=2.0" pyyaml matplotlib seaborn ipython
```

PyTorch may need a platform-specific wheel for your CPU or CUDA environment.

> `pip install -e .` does not currently work: `pyproject.toml` expects a `src/` package that is not in the repository.

## Run the experiments

Preview the run plan without training:

```bash
python -c "from scripts.ablations.config import ABLATION_CONFIG as c; from scripts.ablations.runner import run_neurone_v1_ablations as run; run(dict(c, dry_run=True))"
```

Run the full component study (6 variants × 3 seeds = 18 runs):

```bash
python -c "from scripts.ablations.config import ABLATION_CONFIG as c; from scripts.ablations.runner import run_neurone_v1_ablations as run; run(c)"
```

Outputs go to `neurone_v1_ablation_results/`. Completed runs are reused. An incomplete run directory stops the job, so move it aside or set a new `output_dir`. Use a new output directory whenever the configuration or source changes. Settings are in `scripts/ablations/config.py`.

## Dashboard

A Streamlit app for running trained checkpoints interactively. It performs inference only, not online training.

```bash
cd dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

- One-click T1–T7 scenarios, with pause, step, reset, and optional task cycling
- Live Q-values, TD error, drift events, rewards, and inference latency
- Export of telemetry, event logs, metadata, and graphs
- Checkpoints loaded from GitHub or a local `checkpoints/` folder

Run its 16 tests from the `dashboard/` folder:

```bash
python -m unittest -v test_dashboard
```

See [dashboard/README.md](dashboard/README.md) for checkpoint and secrets configuration.

## Experimental methodology

- Each run trains T1–T7 in order for 10,000 interactions each (70,000 total).
- Evaluation episodes have 1,000 steps and use greedy actions.
- Evaluations per run: 50 pre-task episodes where required, 100 after-task episodes per learned task, and 200 final-policy episodes.
- The after-task evaluations form the retention matrix used for final reward, BWT, and forgetting.
- Seeds: `42`, `123`, `2026`. Architecture, task order, training budget, and evaluation protocol are held fixed.
- Each variant is compared with the full system within the same seed.

### Variants

| Variant | Change from full system |
| --- | --- |
| `full_v1` | None |
| `fixed_ewc` | EWC coefficient fixed at λ = 4 |
| `no_ewc` | No EWC penalty |
| `no_rollback` | No alarm-triggered policy restoration |
| `uniform_replay` | Episodic selection sampled uniformly instead of by TD error |
| `no_episodic_replay` | Episodic samples not used in batches |

### Metrics

`R[k,j]` is the mean episode reward on task `j` after training through task `k`.

| Metric | Definition |
| --- | --- |
| Final average reward | `mean_j R[7,j]` |
| Backward transfer (BWT) | `mean_(j=1..6) [R[7,j] − R[j,j]]`; negative means loss on earlier tasks |
| Mean forgetting | `mean_(j=1..6) 100 [R[j,j] − R[7,j]] / max(abs(R[j,j]), 1e−12)` |
| Collision rate | Collisions / attempted transmissions (idle steps excluded) |
| Throughput proxy | Successful transmissions / all steps (not bits per second) |
| Access-success proxy | Successful transmissions / attempted transmissions |

## Results

### Component study

Values are mean ± sample standard deviation across training seeds. Reward and BWT are points per 1,000-step episode.

| Condition | Seeds | Final average reward | BWT | Mean forgetting | Collision rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full NeuroFlux | 3 | 913.76 ± 4.28 | −25.22 ± 22.10 | 2.47 ± 2.99% | 2.15 ± 1.67% |
| Fixed EWC | 3 | 927.26 ± 10.78 | −18.85 ± 15.35 | 2.22 ± 1.87% | 2.94 ± 1.14% |
| No EWC | 3 | 708.77 ± 2.13 | −245.98 ± 11.54 | 29.19 ± 1.51% | 12.29 ± 0.37% |
| No rollback | 3 | 915.41 ± 14.65 | −26.63 ± 19.21 | 2.94 ± 2.11% | 1.65 ± 1.24% |
| Uniform replay | 2* | 930.01 ± 18.07 | −19.45 ± 19.77 | 2.33 ± 2.42% | 2.39 ± 1.23% |
| No episodic replay | 2* | 932.66 ± 3.85 | −7.35 ± 10.36 | 0.58 ± 1.21% | 1.85 ± 0.22% |

\* Preliminary: the seed `2026` runs were not started. Do not compare these rows directly with the three-seed rows.

**What the results show**

- Removing EWC lowered final reward by 204.99 points on average across matched seeds, with more forgetting and collisions.
- Fixed EWC scored 13.50 points higher than adaptive EWC, so an advantage for adaptive scheduling is not established.
- Removing rollback changed reward by +1.65 points, with mixed signs across seeds.
- The two episodic-replay variants did not perform worse than the full system in the seeds completed.

### Change detector

For the full system, the detector's mean delay was about 648 steps, and about 78% of its alarms did not match a known task boundary under the event-matching rule. It responds to a learning-error statistic and should not be treated as a reliable task-change detector.

### Baseline comparison

Mean reward from a separate seed `42` run (`results/tables/`), not part of the matched study above.

| Task | Random | Greedy myopic | NeuroFlux |
| --- | ---: | ---: | ---: |
| T1 | 406.55 | 963.77 | 998.23 |
| T2 | −335.13 | 491.91 | 911.69 |
| T3 | 64.63 | 767.26 | 984.00 |
| T4 | 717.85 | 999.95 | 999.97 |
| T5 | −367.35 | 441.53 | 853.90 |
| T6 | −584.84 | 239.22 | 635.24 |
| T7 | 794.84 | 1000.00 | 1000.00 |
| **Mean** | **99.51** | **700.52** | **911.86** |

## Reproducibility

- The reported study used the original notebook-backed ablation runner. Its source is stored in `scripts/ablations/source_cells.json`.
- That source matches the archived SHA-256: `71db701c7a31c84dffa794be0aba056db230464014757b928bd734427d3d12b5`.
- Archived per-run source, configuration, status, checkpoints, and metric reports are in `results/ablation/runs/`.
- No exact dependency lockfile is provided, so bit-for-bit reproduction is not claimed. Record your Python, PyTorch, NumPy, OS, and device versions.

## Repository map

```text
NeuroFlux/
├── checkpoints/        # Saved model states
├── dashboard/          # Streamlit inference app and its tests
├── docs/               # System, methods, metrics, protocol, results notes
├── results/            # Archived ablation runs, tables, and figures
├── scripts/            # Environment, agent, training, evaluation, ablations
├── CITATION.cff        # Citation metadata
├── CODE_OF_CONDUCT.md
├── LICENSE
├── pyproject.toml
└── requirements.txt    # Dashboard-oriented dependencies
```

Further reading: [system overview](docs/system_overview.md), [methods](docs/methods.md), [metric definitions](docs/metric_definitions.md), [experiment protocol](docs/experiment_protocol.md), [reproduction](docs/reproduction.md), [results status](docs/results_status.md).

## Limitations

- Occupancy is independent and synthetic, and recent history is given to the agent.
- Real-radio, noisy-sensing, multi-user, and packet-level performance are untested.
- The detector does not classify the type of traffic change.
- EWC importance is a diagonal proxy, not a validated likelihood Fisher matrix.
- Throughput is successes per step, not bit rate or spectral efficiency.
- Comparisons are within this simulator, not against published methods on a shared benchmark.
- Evaluation episodes do not replace independent training seeds when describing uncertainty.

## Future work

- Finish the seed `2026` replay runs and add more seeds.
- Improve detector precision and delay.
- Add noisy sensing, correlated occupancy, and multiple secondary users.
- Add the installable package, experiment configs, and unit tests.
- Publish a dependency lockfile and a tagged release.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite this software.

Licensed under [Creative Commons Attribution-NoDerivatives 4.0 International](LICENSE) (CC BY-ND 4.0).
