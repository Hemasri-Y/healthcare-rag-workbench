# Security & Responsible Use

## Not a medical device
This project is an educational/engineering reference for **informational** retrieval over protocols, SOPs and quality records.
It is **not** a medical device and must not be used for diagnosis, treatment decisions, causality assessment or regulatory determinations.
All bundled data is synthetic.

## Known limitation
The deterministic boundary screen is a tripwire for obvious phrasings; measured recall on unseen paraphrased harmful prompts is low
(`tests/test_triage.py` records the gaps as `xfail`). Do not deploy this in a setting where users may submit real patient questions without
adding your own evaluation and additional safeguards.

## Secrets and PHI
- The OpenRouter API key is entered in the UI and held only in `st.session_state`. It is never read from the environment, written to disk, logged or committed.
- Queries are PHI-redacted before any external LLM call; logs and telemetry store ids, counts, durations and costs only.
- The redaction is pattern-based and **not** a guarantee of de-identification. Do not feed real PHI to this system.

## Reporting a vulnerability
Please use GitHub's **private vulnerability reporting** (Security → Report a vulnerability) rather than a public issue. Include the affected file,
steps to reproduce, and impact. Never include real keys or patient data in a report.
