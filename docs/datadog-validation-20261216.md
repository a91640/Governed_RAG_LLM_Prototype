# Datadog monitoring validation — 16 December 2026

- Kubernetes infrastructure monitoring verified for the governed-rag namespace.
- Five application pods were observed Running and Ready with zero restarts.
- Datadog displayed 9 traces and 24 LLM spans in the selected one-day window.
- One LangGraph execution lasted 6.20 seconds and contained 17 spans.
- Monitor 131257229 evaluates average LLM-span duration over five minutes.
- Application filter: @ml_app:governed-rag @meta.span.kind:llm
- Alert threshold: 10000000000 nanoseconds (10 seconds).
- Historical plotted averages were approximately 1.2–2.2 seconds.
- A simulated Alert notification was received by email at 01:56 UTC.
- Actual threshold-triggered alerting and recovery remain untested.
- AKS power state was verified as Stopped after the session.

These observations are functional validation, not a controlled performance benchmark.
