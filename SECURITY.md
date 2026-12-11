# Security & Privacy Policy

Tacet is built around strict local-first privacy: microphone audio, transcripts, notes, and voiceprints stay on your computer.

## Security Boundaries We Enforce

- **Path safety**: Meeting IDs and recording filenames are strictly validated against directory traversal (`..`, path separators).
- **Verified model downloads**: All downloadable models are checked against pinned SHA-256 hashes before use.
- **Explicit network consent**: Tacet warns whenever an LLM URL points outside `localhost` / private LAN addresses, and webhooks are only sent when explicitly triggered by the user.
- **Voice-sample consent**: Recording a local personal voice sample requires reading freshly prompted phrases verified by Tacet.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, path traversal, unsafe deserialization, SSRF in calendar/webhook handling, or arbitrary code execution), **please do not open a public GitHub issue**.

Instead:
1. Use GitHub's **Security → Advisories → Report a vulnerability** button on this repository (private vulnerability reporting), **or**
2. Contact the maintainers privately with reproduction steps and affected versions.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
