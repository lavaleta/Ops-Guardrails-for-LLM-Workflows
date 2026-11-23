# Ops Guardrails for LLM Workflows

A reference implementation of the production-critical parts of LLM integration that most demos skip: **retries, backoff, dead-letter handling, idempotency, structured logging, and metrics**.

Most "LLM integration" examples show you how to call an API. This one shows you how to run it when the API is slow, rate-limits you, returns garbage, or times out — and how to know that from a dashboard instead of a user complaint.

## What it does

A FastAPI service that:

1. Accepts a request to summarize/extract from a text payload (the "LLM job").
2. Calls an LLM (Claude or OpenAI) through a client with:
   - **Exponential backoff** on rate limits and transient errors
   - **Idempotency keys** so a retried request doesn't double-charge or double-process
   - **Structured JSON logs** with a correlation ID per request
3. On repeated failure, routes the job to a **dead-letter queue** with a reason and a replay path.
4. Exposes **`/metrics`** with success rate, p95 latency, retry count, and DLQ depth.
5. Provides a **`/dlq` endpoint** to inspect and replay failed jobs.

## Why this exists

I've built LLM pipelines in production, and the hard part was never the API call — it was everything around it: what happens when the provider rate-limits you at 2am, how you know a job failed, and how you replay it without duplicating work.

This repo is that pattern, extracted and made public: small enough to read in an afternoon, complete enough to show how a production LLM integration is actually shaped.

## Quickstart

```bash
git clone https://github.com/lavaleta/ops-guardrails-llm.git
cd ops-guardrails-llm
cp .env.example .env   # add your LLM API key
docker compose up --build
