"""EngineController: drives the engine supervisor through the control dir and probes vLLM."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.logs import log_event

from . import controlfile as cf
from .allowlist import NOT_ALLOWED, EngineSettings, parse_settings
from .errors import EngineError

log = logging.getLogger("trishool_miner.agent.engine")


class EngineController:
    def __init__(
        self,
        control_dir: Path,
        base_url: str,
        data_dir: Path,
        http: httpx.AsyncClient | None = None,
        poll_interval_s: float = 0.5,
        ack_timeout_s: float = 20.0,
    ) -> None:
        self.control_dir = Path(control_dir)
        self.base_url = base_url.rstrip("/")
        self.data_dir = Path(data_dir)
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(5.0))
        self.poll_interval_s = poll_interval_s
        self.ack_timeout_s = ack_timeout_s
        self.model_release_id: str | None = None
        self.engine_settings: dict[str, Any] = {}
        self.parsed: EngineSettings | None = None
        self._generation: int | None = None

    @classmethod
    def from_config(cls, config: AgentConfig) -> EngineController:
        return cls(
            control_dir=config.data_dir / "engine" / "control",
            base_url=config.engine_url,
            data_dir=config.data_dir,
        )

    # ---- Engine protocol --------------------------------------------------------------------

    async def start(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> None:
        model_dir = Path(model_dir)
        try:
            model_dir.resolve().relative_to(self.data_dir.resolve())
        except ValueError:
            raise EngineError(NOT_ALLOWED) from None
        parsed = parse_settings(engine_settings, model_dir, model_release_id)
        prev = cf.read_start(self.control_dir)
        gen = (int(prev["generation"]) if prev else 0) + 1
        try:
            cf.write_start(
                self.control_dir, gen, str(model_dir), model_release_id, parsed.engine_settings
            )
        except OSError as e:
            raise EngineError("engine_control_unwritable") from e
        self._generation = gen
        self.parsed = parsed
        self.engine_settings = dict(engine_settings)
        self.model_release_id = model_release_id
        log_event(log, "engine_start_requested", count=gen)

    async def restart(self, reason: str) -> None:
        try:
            gen = cf.bump_generation(self.control_dir)
        except OSError as e:
            raise EngineError("engine_control_unwritable") from e
        if gen is None:
            raise EngineError("engine_not_started")
        self._generation = gen
        log_event(log, "engine_restart_requested", reason=reason, count=gen)

    async def wait_ready(self, timeout_s: float) -> None:
        if self._generation is None:
            raise EngineError("engine_not_started")
        start = time.monotonic()
        deadline = start + timeout_s
        rewritten = False
        while True:
            st = cf.read_state(self.control_dir)
            if st is not None and int(st.get("generation", -1)) >= self._generation:
                if st.get("state") == cf.EXITED:
                    raise EngineError("engine_crash")
                if st.get("state") == cf.READY and await self._probe():
                    return
            elif not rewritten and time.monotonic() - start > self.ack_timeout_s:
                # supervisor never acknowledged (e.g. it ignored a start file written before it
                # booted): re-issue the same request with a new generation, once.
                rewritten = True
                await self.restart("start_not_acknowledged")
            if time.monotonic() >= deadline:
                raise EngineError("engine_start_timeout")
            await asyncio.sleep(self.poll_interval_s)

    async def is_ready(self) -> bool:
        if self._generation is None:
            return False
        st = cf.read_state(self.control_dir)
        if (
            st is None
            or int(st.get("generation", -1)) < self._generation
            or st.get("state") != cf.READY
        ):
            return False
        return await self._probe()

    async def served_model(self) -> str | None:
        """The configured served model name, if the engine lists exactly that id."""
        if self.parsed is None:
            return None
        expected = self.parsed.served_model_name
        try:
            r = await self._http.get(f"{self.base_url}/v1/models")
            r.raise_for_status()
            listed = r.json().get("data") or []
            return expected if any(entry["id"] == expected for entry in listed) else None
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return None

    # ---- helpers ----------------------------------------------------------------------------

    async def _probe(self) -> bool:
        try:
            h = await self._http.get(f"{self.base_url}/health")
            if h.status_code != 200:
                return False
        except httpx.HTTPError:
            return False
        return await self.served_model() is not None
