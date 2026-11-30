# Security

- **Single credential:** `GEMINI_API_KEY`, read from the environment (`.env` locally, git-ignored)
  or from Google Secret Manager (`GCP_SECRET_RESOURCE`) via `latam_podcast.secrets`.
- **No hardcoded secrets:** enforced by `tests/test_security_iac.py` (pattern scan of the repo).
- **Terraform** creates the Secret Manager container only; the value is added out-of-band so it
  never lands in state. Cloud Run receives it through `secret_key_ref`.
- **Runtime guardrails:** `AgentOpsPlugin` blocks prompt injection, secret leakage and internal
  URLs; all logs, spans and memory pass through `PIIRedactor`.
- **Human in the loop:** audio synthesis and publishing require confirmation unless
  `--auto-approve-hitl` is passed explicitly.
- **Synthetic data only:** guests, companies and statistics in the output are fictional.

If you ever paste a key into a chat or commit it by mistake, revoke it in Google AI Studio and
create a new one.
