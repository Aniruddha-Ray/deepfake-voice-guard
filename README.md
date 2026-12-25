# Deepfake voice guard (`audiodf`)

Real-time deepfake voice detection for banking call security. *Imagine Cup 2026, individual entry by Aniruddha Ray.*

It listens to a call and, from 2 seconds of speech on, returns a score and one action: **allow**, **verify** (ask for an extra check) or **escalate** (send to a human fraud analyst; never an automatic reject). It can explain a verdict (SHAP) and add a transcript-based scam-intent check. Runs as a CLI, a FastAPI service, a WebSocket stream or a Kafka worker, with Prometheus and Grafana.

- What the model is, its results and its limits: [MODEL_CARD.md](MODEL_CARD.md)
- How to run a demo: [DEMO_GUIDE.md](DEMO_GUIDE.md)
- How the model was chosen (runs 1-9, rules, outcomes): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- Development log (phases, decisions, mistakes): [docs/AUDIT.md](docs/AUDIT.md)

## The model
**WavLM-Base+ with its top 4 layers fine-tuned**, attentive-statistics pooling and a small head (run 7, seed 0). Scores 2 s windows with a 1 s hop; the call's score is the mean over the windows in the last 10 s. Trained on ASVspoof 5 and ASVspoof 2019 LA with simulated phone impairments (background noise, room echo, bursty packet loss, G.711). Weights are not in git (`artifacts.dvc` is the pointer; see "Model weights").

Risk levels (stored in `artifacts/bundle.json`): verify at score >= 0.0060 (about 10% of genuine ASVspoof 2021 phone callers flagged), escalate at >= 0.90. The score is a ranking value, not a probability.

```
audio chunks (0.5 s, PCM16)
   |  Kafka topic keyed by call_id      or      FastAPI  POST /predict | WS /stream/{call_id}
   v
CallSession (per call): skip silence before speech -> rolling 10 s buffer -> 2 s windows, 1 s hop
   v
WavLM-Base+ per window -> mean of the windows in the last 10 s -> score
   v
risk engine: allow < 0.0060 <= verify < 0.90 <= escalate       (+ Prometheus metrics)
   v
Verdict JSON  ->  optional: SHAP explanation (/explain), scam intent from the transcript (intent)
```

| Test set | EER at 10 s | Fakes missed per 1,000 at the verify level |
|---|---|---|
| ASVspoof 2021 LA eval (real phone channels) | 9.14% | 83 |
| Simulated calls v1 / + babble noise / v2 | 3.06% / 7.00% / 10.78% | 9 / 8 / 6 |
| In-the-Wild (real-world deepfakes, never trained on) | 4.47% | 16 |

More sets and limits: [MODEL_CARD.md](MODEL_CARD.md). Raw numbers: `results/` (served model), `results/history/` (other runs).

### Two models: run 7 (default) and run 8 (optional)
Run 8 is run 7's recipe with more room echo and louder babble in training. It **failed the rule set before its training**: it met 0 of its 5 improvement targets, though it stayed inside every no-regression limit. We adopted it anyway, as an option, because it responds well on noisy calls and gives a gain a bank does feel: **fewer genuine customers sent for an extra check**.

The gain has a price, so run 7 stays the default. Both models at their own serving levels, on the same calls:

| Per 1,000 | Genuine callers asked to verify: run 7 / run 8 | Fakes missed: run 7 / run 8 |
|---|---|---|
| Real phone channels (ASVspoof 2021) | 100 / 100 | **83** / 89 |
| Simulated calls v1 | 139 / **118** | 9 / 11 |
| Simulated calls + babble noise | 374 / **324** | **8** / 12 |
| Simulated calls v2 | 438 / **413** | **6** / 8 |

- **Use run 7** when a missed fake is the main cost (the banking default).
- **Use run 8** when lines are noisy and too many genuine customers are being checked, and 1 to 6 more missed fakes per 1,000 is acceptable. It also sends fewer fakes straight to *escalate*.
- **The gain is not proven beyond training luck.** Run 7 retrained with another random seed also asked about 45 fewer callers per 1,000 on babble. Run 8 was trained once; a second seed would settle it.
- Running both and combining their scores was measured too. It behaves like run 8 (88 fakes missed on phone channels) at twice the compute, so it is not offered.

Run 8 has its own levels (verify 0.0191, escalate 0.9832), stored in its bundle; never use run 7's levels with it. To serve it, point at its folder: `AUDIODF_ARTIFACTS=artifacts_run8_served` for the CLI and API, or `AUDIODF_MODEL_DIR=../artifacts_run8_served` for Docker Compose. Evidence: `results/run8_vs_run7_operating_point.json`; the rule: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Around the detector
- **Explanation agent** (`audiodf/explain/`): KernelSHAP over 2 s x 4-band regions, a faithfulness check, plain-language reasons from a template or an optional cloud LLM (Groq, Gemini or OpenRouter; the numbers in the text are checked against the facts). It shows where the score came from, not proof that a voice is fake.
- **Scam intent** (`audiodf/intent/`): rules over a local Whisper transcript, optionally a bounded LLM. It can only raise the check, never lower it, and never decides alone.
- **Serving** (`audiodf/serving/`, `streaming/`, `deploy/`): FastAPI, Kafka worker, Docker (CPU and GPU images), Prometheus, Grafana, Kubernetes manifests.

## Install and use
```bash
pip install -r requirements-dev.txt          # install the torch build you want first (CPU or CUDA)
# put the final model in artifacts/ (wavlm.pt + bundle.json), or point AUDIODF_ARTIFACTS at it

python -m audiodf predict some.flac                       # one file -> verdict JSON
python -m audiodf explain some.flac --plot out.png        # verdict + SHAP regions + reasons (--provider groq|gemini|openrouter, key in AUDIODF_LLM_API_KEY)
python -m audiodf intent --audio some.flac                # local speech-to-text + scam intent + voice verdict -> one action
python -m audiodf intent --text "caller: ... receiver: ..."
python -m audiodf serve --port 8000                       # API: /predict, /explain, /stream/{id}, /health, /metrics
python -m audiodf consume                                 # Kafka worker (needs a broker)
python -m audiodf produce call.wav --realtime             # simulate a call into Kafka
python -m audiodf benchmark                               # per-stage latency
python -m pytest                                          # 200+ tests, no dataset or GPU needed
```
Stream over a WebSocket: send binary frames of 16 kHz mono PCM16; a JSON verdict arrives each time a 2 s window completes (from 2 s of speech on, then every 1 s); send the text frame `end` for the final verdict. The thresholds in `artifacts/bundle.json` override the config at serving time.

**Call start and end.** The model has no switch of its own; the call platform's audio drives it. A call **starts** when the first chunk with a new `call_id` arrives (Kafka) or a WebSocket opens on `/stream/{call_id}`; no start message is needed. A call **ends** when the platform says so: the last Kafka chunk carries the header `eof=1`, or the WebSocket client sends `end`. Every call gets one final verdict (`"final": true`) whose `ended` field says why the session closed:

| `ended` | When |
|---|---|
| `eof` | the platform signalled the end (normal hang-up) |
| `timeout` | no audio for `stream.session_idle_seconds` (30 s): the platform never sent `eof` (dropped link, crashed connector) |
| `capacity` | closed to make room for a new call at `stream.max_sessions` (1000) |
| `disconnect` | the WebSocket closed without `end` (verdict counted and logged; nobody left to send it to) |

Anything but `eof` may have cut the call short, so its final verdict can rest on less audio. Prometheus counts them in `audiodf_calls_ended_total{reason}`.

Docker (from the repository root):
```bash
docker compose -f deploy/docker-compose.yml up -d                                   # Kafka, API, worker, Prometheus, Grafana
# GPU: add  -f deploy/docker-compose.gpu.yml  and  --build
python deploy/smoke_test.py some.flac other.flac --kafka                            # 13 checks end to end
```

## CI and releases
- **CI** (`.github/workflows/ci.yml`): every push to `main` and every pull request runs the tests and builds the CPU image.
- **CD** (`.github/workflows/release.yml`): pushing a version tag publishes the CPU image to GitHub Container Registry after the tests, a compose-file check and an image smoke test pass:
  ```bash
  git tag v1.0.0 && git push origin v1.0.0
  docker pull ghcr.io/aniruddha-ray/deepfake-voice-guard:1.0.0      # the package is private until you make it public in the package settings
  docker run -p 8000:8000 -v "$PWD/artifacts:/models:ro" ghcr.io/aniruddha-ray/deepfake-voice-guard:1.0.0
  ```
  The weights are not in the image; mount them at `/models`. Nothing is deployed to a server or cluster automatically (none exists yet).

## Retrain and re-evaluate
The datasets are not in the repository and must be downloaded: ASVspoof 5, ASVspoof 2019 LA, ASVspoof 2021 LA eval, In-the-Wild, and for the noise recipe MUSAN, RIRS_NOISES, DEMAND, ESC-50 and the MIT Impulse Response Survey. Paths: `configs/default.yaml` or `AUDIODF_ASV5`, `AUDIODF_DATA`, `AUDIODF_NOISE` and so on.
```bash
python run.py --config configs/run7.yaml --eval-utts 30000     # the final recipe: audit -> index -> train -> tune -> test
python -m audiodf audit --dataset asv5                         # integrity audit (training refuses to start on hard errors)
python -m audiodf evaluate --dataset asv5 --split eval --save-scores
python -m audiodf prepare21 && python -m audiodf evaluate --dataset asv21 --eval-utts 30000 --save-scores   # real phone channels
python -m audiodf render-calls                                 # simulated VoIP calls from clean ASV5 eval clips
python -m audiodf calibrate --scores S.csv --protocol P.tsv --tag T --repeat 20   # risk thresholds on speaker halves
python -m audiodf live-check --scores S.csv --bundle DIR --tag T                  # streaming path vs batched scores
```
Older SVM and RCNN branches and the Whisper branch are still in the code (`--branches`) but are not part of the served model: WavLM alone was as good or better.

## Training and evaluation discipline
- **Pool:** ASV5 train + dev and ASVspoof 2019 train + dev. Three ASV5 dev attacks (A10, A12, A15) and all clips of 25% of ASV5 dev's genuine speakers form the **tuning set**; everything tuned (epoch, thresholds) is chosen on attacks and voices the model never trained on. ASV5 eval and ASVspoof 2019 eval are scored once at the end and never used for tuning. Test splits are refused as training data.
- **Preprocessing** (identical for both classes, mirrored in serving): digital silence filled with +-1 LSB noise, VAD trim of both ends (clip-edge silence was a shortcut: genuine ASV5 clips carry 4-10x more of it), then label-blind impairments in training only.
- **Decision measure:** fakes missed at the verify level, each system's verify level set to flag 10% of genuine ASVspoof 2021 callers. EER is reported but never decides.
- **Thresholds** were set on all 67 ASVspoof 2021 speakers; the escalate level came from a call-audio threshold study.

## Layout
```
audiodf/
  config.py                settings (defaults + YAML + env overrides)
  data/                    protocol readers, audio, VAD, augmentation, impairments, call simulation, integrity audit
  models/                  wavlm.py (served); svm.py, rcnn.py, whisper.py (not served)
  training/ evaluation/    training loops; metrics, calibration, call thresholds, live-check, serving cost
  inference/               engine.py (scoring), session.py (per-call streaming state)
  explain/ intent/ gating/ SHAP explanation agent; scam intent; channel-quality gating (measured, not adopted)
  serving/ streaming/ monitoring/   FastAPI; Kafka glue; Prometheus metrics
  risk.py  artifacts.py    risk actions; versioned model bundle
configs/                   default.yaml; one recipe per run (run6 to run9)
deploy/                    Dockerfiles, compose, Prometheus, Grafana, k8s, smoke test
tests/  docs/              test suite; EXPERIMENTS.md, AUDIT.md
results/                   served model's evidence; history/ = the other runs' reports
```

## Model weights
`artifacts/` is not in git. `artifacts.dvc` is the DVC pointer; a DVC remote has not been set up yet, so for now the weights live on the author's machine only. The optional run 8 bundle (`artifacts_run8_served/`) has no pointer in this repository and is also only on that machine. Treat a missing `artifacts/` as "model not available" and retrain with the recipe above.

## Known limitations
1. **No validation on live bank calls.** The thresholds come from ASVspoof 2021 phone channels and simulated calls; collect labelled production audio before relying on them. Packet loss, voice-activity gaps and echo in production will differ.
2. **Real phone channels are the weakest set** (ASVspoof 2021): 83 of 1000 fakes stay below the verify level. Unseen attacks and codecs can do worse.
3. **Escalate is not a verdict.** At 1 deepfake per 1000 calls, about 96% of calls at the highest level would be genuine customers.
4. **Intent rules** flag 37.8% of normal calls at the highest intent level on an independent dialogue set (0.6% on the set they were built on); the cloud-LLM path did not improve this and is not adopted.
5. **Serving:** GPU about 63 ms per 10 s call in the container, about 235 calls per GPU from the serving-cost study (not a load test of the container); CPU about 5 calls. The Kubernetes manifests are schema-valid but have never run on a cluster.
6. Mostly English read speech in training; other languages untested.
