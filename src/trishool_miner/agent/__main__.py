"""`python -m trishool_miner.agent`: run the box agent until SIGTERM."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from typing import Any

from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.config import AgentConfig, ConfigError
from trishool_miner.agent.engine import EngineController
from trishool_miner.agent.interfaces import ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import configure_logging, log_event
from trishool_miner.agent.runtime import AgentRuntime
from trishool_miner.agent.serve import RequestServer

log = logging.getLogger("trishool_miner.agent")


def build_engine_and_server(
    config: AgentConfig, runtime_holder: dict[str, Any], keys: BoxKeys
) -> tuple[EngineController, RequestServer]:
    """`runtime_holder["runtime"]` is filled in once the runtime exists (it needs both objects)."""
    engine = EngineController.from_config(config)

    def receipt_context() -> ReceiptContext | None:
        runtime = runtime_holder.get("runtime")
        return None if runtime is None else runtime.receipt_context()

    server = RequestServer.from_config(
        config, keys, receipt_context, lambda: engine.engine_settings
    )
    return engine, server


async def amain(config: AgentConfig, box_key: BoxKey | None = None) -> int:
    holder: dict[str, Any] = {}
    keys = BoxKeys.generate()
    engine, server = build_engine_and_server(config, holder, keys)
    runtime = AgentRuntime(config, engine, server, keys=keys, box_key=box_key)
    holder["runtime"] = runtime
    runtime.watchdog.note_process_start()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, runtime.request_stop)
    log_event(log, "agent_start", server_id=None)
    try:
        await runtime.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        runtime.watchdog.mark_clean_shutdown()
        raise
    runtime.watchdog.mark_clean_shutdown()
    log_event(log, "agent_stop")
    return 0


def main() -> int:
    configure_logging()
    try:
        config = AgentConfig.from_env()
        # An operator-attested box stops here if its key file is unreadable, the wrong size or open
        # to others: it never makes a second key over a bad one.
        box_key = BoxKey.load_or_create(config.data_dir) if config.tee_mode == "operator" else None
    except ConfigError as exc:
        log_event(log, "config_error", level=logging.ERROR, reason=str(exc))
        return 2
    if config.redundant_env:
        # Old composes set what the image now carries: still honoured, safe to remove.
        log_event(log, "env_redundant", names=",".join(config.redundant_env))
    if config.hardware_env:
        # An old compose's hardware lines: never used, the agent measures its own hardware.
        log_event(
            log,
            "hardware_env_ignored",
            level=logging.WARNING,
            values=",".join(f"{name}={value}" for name, value in config.hardware_env.items()),
            gpu_devices=config.expect_gpus,
        )
    try:
        return asyncio.run(amain(config, box_key))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
