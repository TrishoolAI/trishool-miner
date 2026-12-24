"""EngineController: drives the engine supervisor through the control dir and probes vLLM."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.engine_liveness import EngineLook
from trishool_miner.agent.logs import log_event

from . import controlfile as cf
from . import crash_reason
from .allowlist import NOT_ALLOWED, EngineSettings, parse_settings
from .engine_cmd import SettingsError, served_model_name
from .errors import EngineError

# A supervisor refusal code: a short machine word, safe to send to the platform.
CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")

log = logging.getLogger("trishool_miner.agent.engine")
# The supervisor run id in a restarts record: what restart_id is built from.
_RUN_ID = re.compile(r"[0-9a-f]{1,32}")


# A fresh engine's first answers can take longer than the platform waits for one (about 20 s on
# a 4-vCPU CPU box, 12 Dec 2026), so customers saw `model_unavailable` for minutes after the box
# said it served. The engine counts as ready only after answering one short request of the box's
# own: this fixed prompt, never anything a customer sent.
WARM_UP_PROMPT = "Hello"
WARM_UP_MAX_TOKENS = 8
# A warm-up answer still coming is never given up before wait_ready's start deadline: there is no
# per-try cut. A cold 4-vCPU CPU engine took 156 s for its first answer (Phala tdx.large, 13 Dec
# 2026); a 120 s cut threw that work away every try and the box never left "engine starting".
# A cut gains nothing: an engine that crashes ends the request at once, and a stuck one is caught
# by the same start deadline either way (13 Dec 2026).
# A first 8-wide burst right after ready got no first token in 20 s (13 Dec 2026): batch
# shapes and kernels are compiled on first use. After the one-request warm-up the box also runs its
# declared width of short streamed requests at once, plus one long prompt of the same fixed word,
# before it counts the engine ready. Bounded; a failed burst is logged and the box reports anyway
# (the platform's own ready check decides).
WARM_UP_BURST_S = 60.0
WARM_UP_LONG_WORDS = 2048  # about one token per word; at most half the context


class EngineController:
    def __init__(
        self,
        control_dir: Path,
        base_url: str,
        data_dir: Path,
        http: httpx.AsyncClient | None = None,
        poll_interval_s: float = 0.5,
        ack_timeout_s: float = 20.0,
        warm_up_width: int = 0,
        warm_up_burst_s: float = WARM_UP_BURST_S,
        warm_up_first_try_s: float = 0.0,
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
        self._warmed_generation: int | None = None
        self.warm_up_width = warm_up_width  # the declared answers-at-once; 0: no burst
        self.warm_up_burst_s = warm_up_burst_s
        # Dev test aid (TRISHOOL_WARM_UP_FIRST_TRY_S): cut each start's first try after this long.
        self.warm_up_first_try_s = warm_up_first_try_s
        self._warm_up_tries: tuple[int | None, int] = (None, 0)  # (generation, tries so far)
        # Start-up steps for the box's status (engine_up, warm_up, warm_up_cut, warmed_up), set by
        # the agent. A refused try (still loading) is retried quietly; only a cut try is a step.
        self.on_step: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
        self._up_generation: int | None = None
        self._try_reported = 0
        # The last burst warm-up: {"width", "ok", "took_ms", "error"}; None before any.
        self.last_warm_up: dict[str, Any] | None = None

    @classmethod
    def from_config(cls, config: AgentConfig) -> EngineController:
        return cls(
            control_dir=config.data_dir / "engine" / "control",
            base_url=config.engine_url,
            data_dir=config.data_dir,
            warm_up_width=config.max_in_flight,
            warm_up_first_try_s=config.warm_up_first_try_s,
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
                self.control_dir,
                gen,
                str(model_dir),
                model_release_id,
                parsed.engine_settings,
                cache_events=parsed.cache_events,
                engine=parsed.engine,
            )
        except OSError as e:
            raise EngineError("engine_control_unwritable") from e
        self._generation = gen
        self.parsed = parsed
        self.engine_settings = dict(engine_settings)
        self.model_release_id = model_release_id
        log_event(log, "engine_start_requested", count=gen)

    async def adopt(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> bool:
        """Take over an engine already serving exactly this load: the agent restarted (it
        restarts itself after a long time offline) while the engine container kept running.
        True only when the last start request names this model dir, release and checked
        settings, the supervisor reports that generation ready, and the engine answers with
        the served model. After a reboot the supervisor reports idle, so nothing is adopted."""
        model_dir = Path(model_dir)
        try:
            parsed = parse_settings(engine_settings, model_dir, model_release_id)
        except EngineError:
            return False
        start = cf.read_start(self.control_dir)
        state = cf.read_state(self.control_dir)
        if (
            start is None
            or state is None
            or not _same_start(start, model_dir, model_release_id, parsed)
        ):
            return False
        generation = start.get("generation")
        if not isinstance(generation, int) or state.get("generation") != generation:
            return False
        if state.get("state") != cf.READY:
            return False
        before = (self._generation, self.parsed)
        self._generation, self.parsed = generation, parsed
        if not await self._probe():
            self._generation, self.parsed = before
            return False
        self.engine_settings = dict(engine_settings)
        self.model_release_id = model_release_id
        log_event(log, "engine_adopted", count=generation)
        return True

    async def restart(self, reason: str) -> None:
        try:
            gen = cf.bump_generation(self.control_dir)
        except OSError as e:
            raise EngineError("engine_control_unwritable") from e
        if gen is None:
            raise EngineError("engine_not_started")
        self._generation = gen
        log_event(log, "engine_restart_requested", reason=reason, count=gen)

    def booted_since(self, epoch: float) -> bool:
        """The supervisor of an engine container started at `epoch` (Unix s) has booted and
        waits for a start: it wrote `idle` at or after that time. A start written before that
        is read as stale and ignored, so the agent waits for this first (v1 box launcher, F4)."""
        state = cf.read_state(self.control_dir)
        if state is None or state.get("state") != cf.IDLE:
            return False
        written = state.get("ts")
        return isinstance(written, int | float) and written >= epoch

    async def start_progress(self) -> dict[str, Any]:
        """The supervisor's progress for the start in hand (phase, counter, CPU ticks: numbers
        and list words only); {} when it has none or it is about another start."""
        state = cf.read_state(self.control_dir)
        if state is None or state.get("generation") != self._generation:
            return {}
        progress = state.get("progress")
        return dict(progress) if isinstance(progress, dict) else {}

    async def serving_release(self) -> str:
        """The model folder the engine really serves, read from the engine, never from this
        process's memory: the supervisor reports the last start's generation ready and
        /v1/models lists that start's served name. "" when it serves nothing."""
        start = cf.read_start(self.control_dir)
        state = cf.read_state(self.control_dir)
        if start is None or state is None or start.get("stop"):
            return ""
        model_dir, settings = start.get("model_dir"), start.get("settings")
        if (
            not isinstance(model_dir, str)
            or not isinstance(settings, dict)
            or state.get("generation") != start.get("generation")
            or state.get("state") != cf.READY
        ):
            return ""
        try:
            name = served_model_name(settings)
        except SettingsError:
            return ""
        return Path(model_dir).name if await self._lists(name) else ""

    def running_model_dir(self) -> Path | None:
        """The model folder the last start request names (None after a stop or before any)."""
        start = cf.read_start(self.control_dir)
        model_dir = start.get("model_dir") if start else None
        return Path(model_dir) if isinstance(model_dir, str) else None

    async def stop(self, timeout_s: float) -> None:
        """End the engine and wait until its process is gone (files closed), so its model
        folder can be deleted. Idle (new supervisor) and exited (older ones) both mean gone."""
        prev = cf.read_start(self.control_dir)
        gen = (int(prev["generation"]) if prev else 0) + 1
        try:
            cf.write_stop(self.control_dir, gen)
        except OSError as e:
            raise EngineError("engine_control_unwritable") from e
        self._generation = None
        self.parsed = None
        self.model_release_id = None
        self.engine_settings = {}
        deadline = time.monotonic() + timeout_s
        while True:
            st = cf.read_state(self.control_dir)
            if (
                st is not None
                and int(st.get("generation", -1)) >= gen
                and st.get("state") in (cf.IDLE, cf.EXITED)
            ):
                log_event(log, "engine_stopped", count=gen)
                return
            if time.monotonic() >= deadline:
                raise EngineError("engine_stop_timeout")
            await asyncio.sleep(self.poll_interval_s)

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
                    # The supervisor's own refusal (spawn_failed, a bad start file) is the reason.
                    refused = st.get("error")
                    if isinstance(refused, str) and CODE.fullmatch(refused):
                        raise EngineError(refused)
                    raise EngineError("engine_crash", crash=crash_reason.clean(st.get("crash")))
                if st.get("state") == cf.READY and await self._probe():
                    if self._up_generation != self._generation:
                        self._up_generation = self._generation
                        await self._emit("engine_up")
                    if await self._warm_up(deadline):
                        return
            elif not rewritten and time.monotonic() - start > self.ack_timeout_s:
                # supervisor never acknowledged (e.g. it ignored a start file written before it
                # booted): re-issue the same request with a new generation, once.
                rewritten = True
                await self.restart("start_not_acknowledged")
            if time.monotonic() >= deadline:
                raise EngineError("engine_start_timeout")
            await asyncio.sleep(self.poll_interval_s)

    def exit_error(self) -> str | None:
        """`engine_crash` once this generation has exited, otherwise None."""
        if self._generation is None:
            return None
        st = cf.read_state(self.control_dir)
        if (
            st is None
            or int(st.get("generation", -1)) < self._generation
            or st.get("state") != cf.EXITED
        ):
            return None
        return "engine_crash"

    def crash_report(self) -> dict[str, Any] | None:
        """The supervisor's report for this start, cleaned (codes and numbers only): the crash
        it exited with, or, while its automatic restart is still starting, the crash that restart
        came from. Never an older crash for a later state; None otherwise."""
        if self._generation is None:
            return None
        st = cf.read_state(self.control_dir)
        if st is None or st.get("generation") != self._generation:
            return None
        if st.get("state") == cf.EXITED:
            return crash_reason.clean(st.get("crash"))
        if st.get("state") == cf.STARTING:
            return crash_reason.clean(st.get("last_crash"))
        return None

    def restarting(self) -> bool:
        """The supervisor is restarting this start's engine by itself after a crash (its one
        automatic restart, also after an exit 0 such as vLLM's EngineDeadError): the state is
        `starting` with the crash it came from."""
        if self._generation is None:
            return False
        st = cf.read_state(self.control_dir)
        return (
            st is not None
            and st.get("generation") == self._generation
            and st.get("state") == cf.STARTING
            and isinstance(st.get("last_crash"), dict)
        )

    def restart_report(self) -> tuple[str, int, dict[str, Any]] | None:
        """This start's automatic restarts that came back ready: (a key for this supervisor
        run of this start, how many so far, the crash the last one came back from, cleaned);
        None when none or malformed."""
        if self._generation is None:
            return None
        st = cf.read_state(self.control_dir)
        if st is None or st.get("generation") != self._generation:
            return None
        restarts = st.get("restarts")
        if not isinstance(restarts, dict):
            return None
        run, count = restarts.get("run"), restarts.get("count")
        crash = crash_reason.clean(restarts.get("crash"))
        # restart_id on the wire is "<generation>:<run>", ^[0-9a-f:]{1,40}$ (vectors rev 15).
        if not isinstance(run, str) or not _RUN_ID.fullmatch(run) or crash is None:
            return None
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            return None
        return f"{self._generation}:{run}", count, crash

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
        return expected if await self._lists(expected) else None

    async def _lists(self, name: str) -> bool:
        """/health is 200 and /v1/models lists exactly this id."""
        try:
            health = await self._http.get(f"{self.base_url}/health")
            if health.status_code != 200:
                return False
            r = await self._http.get(f"{self.base_url}/v1/models")
            r.raise_for_status()
            listed = r.json().get("data") or []
            return any(entry["id"] == name for entry in listed)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return False

    async def describe(self) -> dict[str, Any] | None:
        """Engine name, block size and cache capacity, once the engine is answering."""
        from trishool_miner.agent.engine.metrics import parse_metrics

        try:
            metrics, version = await asyncio.gather(self._text("/metrics"), self._version())
        except Exception:
            log.debug("engine_metrics_unavailable", exc_info=True)
            return None
        sample = parse_metrics(metrics or "")
        if (
            sample is None
            or not version
            or sample.block_tokens is None
            or sample.capacity_tokens is None
        ):
            return None
        return {
            "name": sample.name,
            "version": version,
            "block_tokens": sample.block_tokens,
            "capacity_tokens": sample.capacity_tokens,
            "cache_events": bool(self.parsed and self.parsed.cache_events),
        }

    async def liveness(self, timeout_s: float) -> EngineLook:
        """One stuck check (slow vs stuck S1): `/health` and the token counters, each bounded by
        `timeout_s`. A miss is a failed health check or no counters, never an error."""
        from trishool_miner.agent.engine.metrics import parse_metrics

        healthy, metrics = await asyncio.gather(
            self._healthy(timeout_s), self._text("/metrics", timeout_s)
        )
        sample = parse_metrics(metrics or "")
        counters = (sample.prompt_tokens_total, sample.generation_tokens_total) if sample else ()
        known = [count for count in counters if count is not None]
        return EngineLook(healthy=healthy, tokens=sum(known) if known else None)

    async def _healthy(self, timeout_s: float) -> bool:
        try:
            response = await self._http.get(f"{self.base_url}/health", timeout=timeout_s)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    # ---- helpers ----------------------------------------------------------------------------

    async def _text(self, path: str, timeout_s: float | None = None) -> str | None:
        bound = {} if timeout_s is None else {"timeout": timeout_s}
        try:
            response = await self._http.get(f"{self.base_url}{path}", **bound)
        except httpx.HTTPError:
            return None
        return response.text if response.status_code == 200 else None

    async def _version(self) -> str:
        # SGLang has no /version route; /get_server_info carries it (with the whole server
        # config, of which only the version is read).
        sglang = self.parsed is not None and self.parsed.engine == "sglang"
        path = "/get_server_info" if sglang else "/version"
        try:
            response = await self._http.get(f"{self.base_url}{path}")
            response.raise_for_status()
            version = response.json().get("version")
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return ""
        return version if isinstance(version, str) else ""

    async def _probe(self) -> bool:
        return await self.served_model() is not None

    async def _warm_up(self, deadline: float) -> bool:
        """True once this engine generation has answered one warm-up completion."""
        if self._generation is not None and self._warmed_generation == self._generation:
            return True
        name = self.parsed.served_model_name if self.parsed is not None else None
        if name is None:
            return False
        wait_s = max(1.0, deadline - time.monotonic())
        gen, tries = self._warm_up_tries
        tries = tries + 1 if gen == self._generation else 1
        self._warm_up_tries = (self._generation, tries)
        if tries == 1 and self.warm_up_first_try_s > 0:
            wait_s = max(1.0, min(wait_s, self.warm_up_first_try_s))
        if tries == 1 or self._try_reported == 0:
            self._try_reported = tries
            await self._emit("warm_up", attempt=tries)
        began = time.monotonic()
        try:
            r = await self._http.post(
                f"{self.base_url}/v1/completions",
                json={
                    "model": name,
                    "prompt": WARM_UP_PROMPT,
                    "max_tokens": WARM_UP_MAX_TOKENS,
                    "temperature": 0,
                },
                timeout=httpx.Timeout(wait_s),
            )
        except httpx.HTTPError as e:
            after_ms = int((time.monotonic() - began) * 1000)
            log_event(
                log,
                "engine_warm_up_failed",
                attempt=tries,
                after_ms=after_ms,
                error=type(e).__name__,
            )
            self._try_reported = 0  # the next try is a step of its own
            reason = "timeout" if isinstance(e, httpx.TimeoutException) else "unreachable"
            await self._emit("warm_up_cut", attempt=tries, after_ms=after_ms, reason=reason)
            return False
        if r.status_code != 200:
            log_event(log, "engine_warm_up_refused", status=r.status_code)
            return False
        took_ms = int((time.monotonic() - began) * 1000)
        log_event(log, "engine_warmed_up", duration_ms=took_ms)
        await self._emit("warmed_up", attempt=tries, took_ms=took_ms)
        await self._warm_up_burst(deadline)
        self._warmed_generation = self._generation
        return True

    async def _emit(self, step: str, **detail: Any) -> None:
        if self.on_step is not None:
            await self.on_step(step, detail)

    async def _warm_up_burst(self, deadline: float) -> None:
        """Run the declared width of short streamed requests at once plus one long prompt, within
        the burst bound and the start deadline. Never raises; the result is `last_warm_up`."""
        parsed = self.parsed
        if parsed is None or self.warm_up_width < 1:
            return
        settings = parsed.engine_settings
        width = self.warm_up_width
        seqs = settings.get("max_num_seqs")
        if isinstance(seqs, int) and not isinstance(seqs, bool) and seqs >= 1:
            width = min(width, seqs)
        context = settings.get("max_model_len")
        words = WARM_UP_LONG_WORDS
        if isinstance(context, int) and not isinstance(context, bool):
            words = max(1, min(words, context // 2))
        prompts = [WARM_UP_PROMPT] * width + [" ".join([WARM_UP_PROMPT] * words)]
        bound = min(self.warm_up_burst_s, deadline - time.monotonic())
        began = time.monotonic()
        error: str | None = None
        first_ms: list[int] = []
        if bound <= 0:
            error = "timeout"
        else:
            try:
                async with asyncio.timeout(bound):
                    results = await asyncio.gather(
                        *(self._stream_one(parsed.served_model_name, p, bound) for p in prompts)
                    )
                failed = [r for r in results if isinstance(r, str)]
                first_ms = [r for r in results if isinstance(r, int)]
                error = failed[0] if failed else None
            except TimeoutError:
                error = "timeout"
        took_ms = int((time.monotonic() - began) * 1000)
        self.last_warm_up = {
            "width": width,
            "ok": error is None,
            "took_ms": took_ms,
            "error": error,
        }
        log_event(
            log,
            "engine_burst_warm_up",
            level=logging.INFO if error is None else logging.WARNING,
            count=width,
            outcome="ok" if error is None else "failed",
            reason=error,
            duration_ms=took_ms,
            ttft_ms=max(first_ms) if first_ms else None,
        )

    async def _stream_one(self, model: str, prompt: str, bound: float) -> int | str:
        """One streamed warm-up completion: its first-token time in ms, or a failure word."""
        began = time.monotonic()
        first: int | None = None
        try:
            async with self._http.stream(
                "POST",
                f"{self.base_url}/v1/completions",
                json={
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": WARM_UP_MAX_TOKENS,
                    "temperature": 0,
                    "stream": True,
                },
                timeout=httpx.Timeout(bound),
            ) as r:
                if r.status_code != 200:
                    return "refused"
                async for line in r.aiter_lines():  # read to the end: decode shapes run too
                    if first is None and line.startswith("data:") and "[DONE]" not in line:
                        first = int((time.monotonic() - began) * 1000)
        except httpx.HTTPError:
            log.debug("engine_burst_request_failed", exc_info=True)
            return "unreachable"
        return first if first is not None else "no_tokens"


def _same_start(
    start: dict[str, Any], model_dir: Path, model_release_id: str, parsed: EngineSettings
) -> bool:
    """The start request is for this load: same dir, release and checked settings."""
    wanted = json.loads(json.dumps(parsed.engine_settings))
    return (
        start.get("model_dir") == str(model_dir)
        and start.get("model_release_id") == model_release_id
        and start.get("settings") == wanted
        and bool(start.get("cache_events")) == parsed.cache_events
        and start.get("engine", "vllm") == parsed.engine
    )
