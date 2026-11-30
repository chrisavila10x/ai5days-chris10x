# Transformación de IA en LATAM — Podcast ADK Swarm

A synthetic, public-ready **Google ADK** multi-agent system that produces a Spanish-language
biweekly podcast on *AI Transformation in LATAM*: a 1-year calendar (26 episodes), two
~15-minute scripts, cover art with graphical descriptions, Spanish audio, and a zero-backend
static web page to browse everything.

> All guests, companies and figures are fictional. No Google-internal code, data, URLs or
> credentials are used. Only a `GEMINI_API_KEY` is required.

## Agents (`SequentialAgent` inside an ADK `App`)

![Arquitectura y Flujo de Agentes — Transformación de IA en LATAM (Google ADK)](docs/assets/images/agent_architecture.jpg)

| # | Agent | Model (routing) | Output |
|---|-------|-----------------|--------|
| 1 | `CalendarAgent` | planner `gemini-4-argon` | 26-episode biweekly calendar (`docs/data/calendar.json`) |
| 2 | `ScriptAgent` | planner `gemini-4-argon` | 2 scripts of ~15 min (`docs/data/scripts/`) |
| 3 | `ImageAgent` | fast `gemini-3.5-flash-lite` + `gemini-nano-banana-2.1` | cover PNGs + Spanish graphical descriptions |
| 4 | `ConsolidatorPublisherAgent` | fast `gemini-3.5-flash-lite` + `gemini-3.8-flash-tts` | WAV audio + `docs/data/podcast_data.json` |

Open [`docs/index.html`](docs/index.html) directly in a browser (no server) or publish `docs/`
with GitHub Pages.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in .env (git-ignored)
PYTHONPATH=src python -m latam_podcast.runner --auto-approve-hitl
pytest -q                        # offline: unit tests + golden-dataset evaluation
```

Without `--auto-approve-hitl` the audio and publish tools pause and ask for human confirmation
(ADK `request_confirmation` with resumability).

## AgentOps rubric coverage (19 criteria)

See [`docs/RUBRIC_MATRIX.md`](docs/RUBRIC_MATRIX.md) for the criterion → file mapping.

## Repository layout

```
src/latam_podcast/
  agents/         instructions (constitution) + SequentialAgent swarm
  tools/          artwork, audio, publish tools; Gemini media helpers
  plugins/        AgentOpsPlugin: guardrails, intent/outcome logs, spans
  observability/  JSON logging, OpenTelemetry tracing, PII redaction
  memory/         SQLite sessions, async memory, history compaction
  hitl/           human-in-the-loop confirmation
infra/terraform/  Secret Manager, Cloud Run job, Artifact Registry, GCS site bucket
tests/            unit, golden-dataset eval, security/IaC and rubric tests
docs/             static site + generated episodes (images, audio, data)
```

## Security

Secrets are injected from the environment or Secret Manager only — see [SECURITY.md](SECURITY.md).
