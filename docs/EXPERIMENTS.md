# Experiments: how the served model was chosen

Nine training runs led to the served model (**run 7, seed 0, WavLM-Base+ alone**). This page gives each run's change, the rule it was judged by and the outcome. The full narrative, with mistakes, is in [AUDIT.md](AUDIT.md); where that log cites a rule in `new_plan.md` (the working plan, not in this repository), the rule is summarised here.

## Runs at a glance

EER at 10 s of speech on the ASVspoof 5 eval subset (30k clips). Runs 1-3 are fused SVM + RCNN; runs 4-8 are WavLM alone; run 9 is WavLM + Whisper fused.

| Run | What changed | ASV5 EER | Outcome |
|---|---|---|---|
| 1 | SVM + RCNN, trained on ASV5 train only | 33.0% | baseline |
| 2 | pooled ASV5 + ASVspoof 2019, tuned on held-out attacks and speakers | 31.6% | replaced run 1 |
| 3 | real codecs rendered with ffmpeg | 29.4% | gain below the bar; moved to a pretrained front end |
| 4 | WavLM-Base+, top 4 layers fine-tuned | 5.43% | adopted (fused with SVM and RCNN: 5.51%) |
| 5 | EnCodec copies added (18%) | 5.51% | adopted by its rule, then replaced by run 4 after the call tests |
| 6 | noise, room echo, bursty packet loss, G.711; EnCodec 7% | 4.46% | not adopted: about 1 point worse on clean phone audio |
| **7** | **run 6 without EnCodec** | **5.74%** | **served, by an explicit override of its rule (below)** |
| 8 | more echo, measured rooms, babble down to 0 dB | 5.73% | failed its rule (0 of 5 targets); later adopted as an option, not the default |
| 9 | Whisper-small encoder fused with run 7 (65 / 35) | 5.72% | not adopted: worse on real phone lines |

## The comparison that decided

Each system's verify level is set to flag 10% of genuine ASVspoof 2021 phone callers. The measure is how many fakes stay below it, then how many genuine callers are asked to verify.

| Per 1,000 | Fakes missed: phone lines / calls v1 / babble / calls v2 | Genuine callers asked to verify: same order |
|---|---|---|
| Run 4 | 80 / 13 / 24 / 75 | 100 / 165 / 403 / 297 |
| Run 6 | 98 / 12 / 13 / 8 | 100 / 109 / 332 / 406 |
| **Run 7, seed 0 (served)** | **83 / 9 / 8 / 6** | **100 / 139 / 374 / 438** |
| Run 7, seed 1 | 84 / 10 / 11 / 8 | 100 / 136 / 329 / 412 |
| Run 8 | 89 / 11 / 12 / 8 | 100 / 118 / 324 / 412 |
| Run 9, fused | 97 / 15 / 16 / 10 | 100 / 108 / 292 / 367 |

Run 7 misses the fewest fakes on every call set and is 3 per 1,000 behind run 4 on phone lines. **The price is verification load on bad lines:** on noisy or echoey simulated calls, 37-44% of genuine callers are asked to verify. That was accepted because a missed fake costs a bank far more than an extra check.

| EER at 10 s | Run 4 | Run 6 | Run 7 | Run 8 | Run 9, fused |
|---|---|---|---|---|---|
| ASVspoof 2019 | 4.85% | 5.82% | 5.33% | 5.32% | 5.40% |
| ASVspoof 2021, real phone channels | 8.81% | 9.86% | 9.14% | 9.42% | 9.83% |
| Simulated calls v1 | 4.96% | 3.18% | 3.06% | 3.03% | 2.96% |
| Simulated calls + babble | 15.54% | 7.75% | 7.00% | 6.29% | 6.21% |
| Simulated calls v2 (held-out noise, echo, loss) | 16.95% | 11.41% | 10.78% | 10.47% | 9.62% |

## Rules set before each result

| Run | Rule | Result |
|---|---|---|
| 2 | lower fused ASV5 EER than run 1 | met |
| 3 | fused ASV5 EER <= 28.6% | missed (29.4%), so WavLM came next |
| 4 | fused ASV5 EER <= 24.4% | met (5.51%) |
| 5 | EnCodec conditions C04 <= 11.6% and C07 <= 15.5%, overall <= 5.73% | met (9.40 / 10.54 / 5.51%) |
| 5 vs 4 | on simulated calls: lower EER, bootstrap interval excluding zero | run 4 won (4.96 vs 7.45%) |
| 6 | at most +0.5 / +0.3 points on ASVspoof 2019 / 2021 against run 4 | missed (+0.97 / +1.05) |
| 7 | ASVspoof 2019 <= 5.15%, 2021 <= 9.11%, ASV5 <= 5.93%, babble <= 11.7%, v2 <= 13.6%, packet-loss rise <= +10 points | **two missed, by 0.18 and 0.03 points; the rest met** |
| 8 | no regression, and 4 of 5 echo / babble targets | no regression, 0 of 5 targets |
| 9 | ASVspoof 2021 <= 8.64%, fakes caught >= 93.0%, GPU cost <= 1.7x | all three missed (9.83%, 90.3%, 1.79x) |

**Runs 7 and 8 are the exceptions to "apply the rule as written"** (run 8: next section). Run 7 missed two clean-phone limits narrowly and was adopted anyway, as a recorded decision, for its gain on noisy, echoey and lossy calls. The "fakes missed" measure was chosen afterwards, on 2026-10-08, and supports that choice; it did not exist when run 7 was judged.

## Run 8 as an option (decided 2026-12-25)

Run 8 failed its rule, and that verdict stands. It was adopted afterwards, by a recorded override, as a second model that can be served instead of run 7. The reason is verification load: at a verify level that flags the same 10% of genuine phone callers, run 8 asks fewer genuine callers to verify on simulated calls. It also misses more fakes, which is why run 7 stays the default.

| Run 8 minus run 7, per 1,000 [95% interval] | Genuine callers asked to verify | Fakes missed |
|---|---|---|
| Phone lines | +0.1 [-3.9, +4.0] | +6.0 [+3.6, +8.4] |
| Calls v1 | -21.7 [-28.3, -15.2] | +1.5 [-0.2, +3.1] |
| Babble | -49.6 [-60.8, -39.2] | +4.2 [+1.7, +6.7] |
| Calls v2 | -25.0 [-33.4, -16.9] | +1.9 [+0.3, +3.8] |

- **Read with care:** the intervals cover clip sampling with the levels held fixed. They do not cover seed-to-seed change, and run 8 was trained with one seed. Run 7's own second seed asked 45 fewer per 1,000 to verify on babble and 26 fewer on v2, so much of this gain may be run-to-run variation.
- **Levels:** verify 0.0191 flags 10% of genuine ASVspoof 2021 callers. Escalate 0.9832 flags the same 1.92% of them as run 7 does at 0.90. At those levels run 8 escalates fewer fakes (674 against 719 per 1,000 on phone lines, 292 against 413 on babble).
- **Both models together** (mean score, or either one flags, at the same 10% budget): 88-89 fakes missed per 1,000 on phone lines against run 7's 83, with run 8's lower verification load, at twice the compute. Not offered.

## How much is noise

Run 7 was trained twice with only the seed changed. EER moved by 0.00-0.15 points on clean sets and 0.36-0.56 on noisy ones, so differences under about 0.5 points on noisy sets are not evidence. Run 8's gains on v2 are inside that range.

## Tried and not adopted

- **Classical denoising** (ffmpeg `afftdn`) before the model: worse on every call set (v1 4.96 -> 5.91%, babble 15.54 -> 17.62%, measured on run 4).
- **Channel-quality gate** choosing Whisper's weight per call: better on noisy calls (v2 9.41%), but phone lines 9.46% against a limit of 9.29%.
- **Cloud LLM for scam intent:** 53.3% of normal calls flagged high on the independent set (limit 10%), and 137 of 500 requests failed.

## Files

- Recipes: `configs/run6.yaml`, `run7.yaml`, `run7_seed1.yaml`, `run8.yaml`, `run9.yaml`. Runs 1-5 predate the per-run configs; their commands are in AUDIT.md.
- The served model's evidence is in `results/`; every other run's reports are in `results/history/`. A file AUDIT.md cites as `results/X` that is not there is at `results/history/X`.
- Training logs, most per-clip scores and the original notebook prototype stay in the archived [Audio-Deepfake-Detection](https://github.com/Aniruddha-Ray/Audio-Deepfake-Detection) repository. Weights of runs other than 7 are not published.
