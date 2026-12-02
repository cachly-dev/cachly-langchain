# langchain-cachly

> **cachly today:** cachly is a shared team memory for AI coding tools, connected over MCP. "Explain it once. Every AI knows it." It works with Claude Code, Cursor, GitHub Copilot, Windsurf, Cline, Zed, Codex CLI, Gemini CLI, Google Antigravity, Grok Build and JetBrains IDEs, and there is an Obsidian plugin. Set it up with:
>
> ```bash
> npx @cachly-dev/mcp-server@latest autopilot
> ```
>
> More at [cachly.dev](https://cachly.dev/?utm_source=github&utm_medium=repo&utm_campaign=cachly-langchain).
>
> **This repository:** a community-maintained Python client. It provides a LangChain semantic cache (CachlySemanticCache) that stores and looks up LLM answers through the cachly semantic cache service. The shared team memory itself is set up through the command above, not through this client.
> By default, no generative AI model reads or rewrites your lessons. A small ranking model in the EU only scores them.

> **Cachly semantic cache for LangChain** — fleet-wide LLM response caching by meaning, not by exact string match. Zero extra dependencies.

[![PyPI](https://img.shields.io/pypi/v/langchain-cachly?color=blue&logo=pypi)](https://pypi.org/project/langchain-cachly/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)](https://pypi.org/project/langchain-cachly/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## The problem

Your users ask the same question dozens of different ways. Without semantic caching, every rephrasing hits your LLM and costs money. `RedisCache` only catches exact duplicates. `RedisSemanticCache` requires a local embedding model per instance.

**langchain-cachly** uses server-side similarity search — one managed service, shared across your whole fleet.

## Quick start

```bash
pip install langchain-cachly
```

```python
import langchain
from langchain_cachly import CachlySemanticCache

langchain.llm_cache = CachlySemanticCache(
    vector_url="https://api.cachly.dev/v1/sem/YOUR_VECTOR_TOKEN",
    threshold=0.92,   # cosine similarity 0–1; 0.92 recommended
    ttl=86400,        # seconds; default 24 h
)

from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")

llm.predict("What is semantic caching?")           # → LLM called, answer cached
llm.predict("Can you explain semantic caching?")   # → cache HIT, $0 LLM cost
```

Get your `CACHLY_VECTOR_URL` from [cachly.dev](https://cachly.dev) — free tier available.

## Why CachlySemanticCache?

| Feature | RedisCache | RedisSemanticCache | **CachlySemanticCache** |
|---|---|---|---|
| Match type | Exact | Per-user embedding | Cluster-wide semantic |
| Infra needed | Redis | Redis + embedding model | None (managed) |
| Embeddings | ❌ | Local model | Managed (server-side) |
| Cross-instance sharing | ❌ | ❌ | ✅ |
| Extra dependencies | `redis` | `redis` + embedding lib | **None** (stdlib only) |
| Cold start | Fast | Slow (model load) | Fast |

## Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vector_url` | `str` | required | Full Cachly semantic URL incl. token |
| `threshold` | `float` | `0.92` | Min cosine similarity for a cache hit |
| `ttl` | `int` | `86400` | TTL in seconds (24 h) |

## Async support

`CachlySemanticCache` implements the full `BaseCache` interface including `alookup`, `aupdate`, and `aclear` via thread-pool delegation — compatible with `langchain`'s async chains out of the box.

## Fail-open design

Network errors and HTTP failures return `None` (cache miss) and are logged at `WARNING` level. The cache never raises in the hot path — your LLM calls always complete even if cachly is temporarily unreachable.

## Links

- [cachly.dev](https://cachly.dev) — Free signup, dashboard, pricing
- [Docs](https://cachly.dev/docs/integrations/langchain) — Full integration docs
- [GitHub](https://github.com/cachly-dev/langchain-cachly)
