"""Foundation layer — provider-agnostic plumbing.

LLM wrapper, prompt rendering, guardrails, attachment extraction,
persistence and request metrics. No AI-architecture opinion lives here:
every other layer may depend on ``foundation``; ``foundation`` depends
only on ``app.config``.
"""
