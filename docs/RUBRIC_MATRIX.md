# AgentOps Code Review Matrix — criterion → implementation

| # | Criterion | Where it lives |
|---|-----------|----------------|
| 1.1 | Comprehensive tool docstrings | `tools/image_tools.py`, `tools/media_publisher_tools.py` (Args/Returns) |
| 1.2 | Descriptive tool names | `generate_episode_artwork`, `synthesize_episode_audio`, `publish_static_podcast_site` |
| 1.3 | Explicit JSON schemas | `schemas.py` (Pydantic v2) → `response_json_schema` in `agents/swarm.py` |
| 1.4 | Guided error handling | `tools/common.py::guided_error` → `recovery_instructions` |
| 2.1 | Robust system instructions | `agents/instructions.py::CONSTITUTION` |
| 2.2 | History compaction | `memory/session_memory.py::create_events_compaction_config` (ADK `EventsCompactionConfig`) |
| 2.3 | Persistent session state | `SqliteSessionService` + SQLite `PersistentMemoryService` |
| 2.4 | Async memory operations | `PersistentMemoryService.schedule_consolidation` (`asyncio.create_task`) |
| 3.1 | Multi-agent patterns | `SequentialAgent` pipeline in `agents/swarm.py` |
| 3.2 | Strategic model routing | `config.py` routing table: planner vs fast vs image vs TTS |
| 3.3 | Guardrails & policy plugins | `plugins/agentops_plugin.py` (injection, secret and URL guards) |
| 3.4 | Human-in-the-loop hooks | `hitl/confirmation.py` + `ResumabilityConfig`, used by audio and publish tools |
| 4.1 | Structured JSON logging | `observability/logging_json.py` |
| 4.2 | Intent vs outcome capture | `AgentOpsPlugin` paired `intent=` / `outcome=` logs |
| 4.3 | Distributed tracing | `observability/tracing.py` (OpenTelemetry, JSONL + optional OTLP) |
| 4.4 | PII redaction | `observability/pii_redactor.py` |
| 5.1 | Automated evaluation suite | `tests/evals/golden_dataset.json` + `tests/test_eval_golden.py` |
| 5.2 | Infrastructure as Code | `infra/terraform/*.tf`, `Dockerfile`, `.github/workflows/ci.yml` |
| 5.3 | Secure secret management | `secrets.py`, Secret Manager in Terraform, `.gitignore`, `tests/test_security_iac.py` |

`tests/test_rubric_compliance.py` asserts that every referenced file and symbol exists.
