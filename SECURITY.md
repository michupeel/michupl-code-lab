# Security

Report vulnerabilities through GitHub's private vulnerability reporting when available. Avoid including credentials, user data or unpublished holdout content in public reports.

Model outputs and external tasks are untrusted inputs. Any future code-executing evaluator must use isolated containers, a non-root user, explicit CPU and memory caps, a timeout, file size limits and temporary storage. Credentials, host directories and Docker socket access are excluded. Provision dependencies separately and disable network access during evaluated execution. Record the verified isolation settings for each official harness.
