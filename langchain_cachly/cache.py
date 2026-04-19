"""CachlySemanticCache — pgvector-backed semantic LLM cache for LangChain."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Optional

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load.dump import dumps
from langchain_core.load.load import loads

logger = logging.getLogger(__name__)


class CachlySemanticCache(BaseCache):
    """Semantic LLM cache backed by `cachly.dev` — a managed semantic cache service.

    Unlike ``RedisSemanticCache`` (per-user embeddings) or ``GPTCache``
    (local FAISS), Cachly performs server-side similarity search so that
    semantically equivalent prompts share a single cached answer across your
    entire fleet — no local embedding model required, no infrastructure to manage.

    Features:

    * **Zero extra dependencies** — uses only ``urllib`` from the Python stdlib.
    * **Sync + async** — ``lookup``/``update`` are synchronous;
      ``alookup``/``aupdate`` delegate to a thread pool via
      ``asyncio.get_event_loop().run_in_executor``.
    * **Fail-open** — any network or HTTP error returns ``None`` (cache miss)
      and is logged at WARNING level; it never raises in the hot path.
    * **Namespace isolation** — each unique ``llm_string`` (model + params hash)
      gets its own namespace prefix, matching LangChain's other semantic caches.
    * **TTL** — configurable; default 86 400 s (24 h).

    Example:

    .. code-block:: python

        import langchain
        from langchain_cachly import CachlySemanticCache

        langchain.llm_cache = CachlySemanticCache(
            vector_url="https://api.cachly.dev/v1/sem/YOUR_VECTOR_TOKEN",
            threshold=0.92,   # cosine similarity, 0–1; 0.92 recommended
            ttl=86400,        # seconds
        )

        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o")
        llm.predict("What is semantic caching?")           # → LLM called, cached
        llm.predict("Can you explain semantic caching?")   # → cache HIT, $0 cost

    Get your ``CACHLY_VECTOR_URL`` from the dashboard at https://cachly.dev.
    """

    def __init__(
        self,
        vector_url: str,
        threshold: float = 0.92,
        ttl: int = 86400,
    ) -> None:
        """Create a CachlySemanticCache.

        Args:
            vector_url: Full Cachly semantic endpoint URL including the bearer
                token, e.g. ``https://api.cachly.dev/v1/sem/cky_live_XXXX``.
            threshold: Minimum cosine similarity (0–1) to accept a cache hit.
                Higher values require closer matches.  Default: 0.92.
            ttl: Time-to-live in seconds for each cache entry.  Default: 86400.
        """
        import urllib.request  # noqa: PLC0415

        self._urllib = urllib.request
        self.vector_url = vector_url.rstrip("/")
        self.threshold = threshold
        self.ttl = ttl

    def _namespace(self, llm_string: str) -> str:
        return "lc:" + hashlib.md5(llm_string.encode(), usedforsecurity=False).hexdigest()[:12]

    def _to_generations(self, payload: dict) -> Optional[RETURN_VAL_TYPE]:
        try:
            items = payload.get("results") or []
            if not items:
                return None
            raw = items[0].get("value")
            if raw is None:
                return None
            return [loads(raw)]
        except Exception:
            return None

    def _http_post(self, path: str, body: dict) -> Optional[dict]:
        import json as _json  # noqa: PLC0415

        try:
            data = _json.dumps(body).encode()
            req = self._urllib.Request(
                f"{self.vector_url}{path}",
                data=data,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with self._urllib.urlopen(req, timeout=5) as resp:
                if resp.status in (200, 201):
                    return _json.loads(resp.read())
        except Exception as exc:
            logger.warning("CachlySemanticCache HTTP error (%s): %s", path, exc)
        return None

    def lookup(self, prompt: str, llm_string: str) -> Optional[RETURN_VAL_TYPE]:
        payload = self._http_post(
            "/search",
            {
                "query": prompt,
                "namespace": self._namespace(llm_string),
                "threshold": self.threshold,
                "limit": 1,
            },
        )
        return None if payload is None else self._to_generations(payload)

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        if not return_val:
            return
        self._http_post(
            "/set",
            {
                "key": prompt,
                "value": dumps(return_val[0]),
                "namespace": self._namespace(llm_string),
                "ttl": self.ttl,
            },
        )

    def clear(self, **kwargs: Any) -> None:
        llm_string = kwargs.get("llm_string", "")
        self._http_post("/flush", {"namespace": self._namespace(llm_string)})

    async def alookup(self, prompt: str, llm_string: str) -> Optional[RETURN_VAL_TYPE]:
        import asyncio  # noqa: PLC0415

        return await asyncio.get_event_loop().run_in_executor(
            None, self.lookup, prompt, llm_string
        )

    async def aupdate(
        self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE
    ) -> None:
        import asyncio  # noqa: PLC0415

        await asyncio.get_event_loop().run_in_executor(
            None, self.update, prompt, llm_string, return_val
        )

    async def aclear(self, **kwargs: Any) -> None:
        import asyncio  # noqa: PLC0415

        await asyncio.get_event_loop().run_in_executor(None, self.clear, **kwargs)
