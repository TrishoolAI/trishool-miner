"""Engine features as the heartbeat reports them.

`settings_digest`: sha256 over the canonical JSON (sorted keys, no spaces, UTF-8) of the engine
settings the box started with, exactly as the signed manifest carried them. Shown beside the
release's own digest on the platform; the signed manifest is the lock, this is the echo.
`FeatureCounts`: whole-number counters since the agent started, never request text.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


def settings_digest(settings: dict[str, Any]) -> str:
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class FeatureCounts:
    tool_requests: int = 0
    tool_calls_parsed: int = 0
    reasoning_replies: int = 0
    # Answers the model ended itself (finish "stop") with no answer text and no tool call
    # (thinking only, or nothing): the only sign of blank answers on sealed traffic, whose text
    # the platform can't read. Answers cut by max_tokens are not counted.
    blank_replies: int = 0
    image_requests: int = 0
    image_failed: int = 0
    proofs_made: int = 0

    def fields(self) -> dict[str, int]:
        """Heartbeat fields: a feature nobody used (or that is off) sends nothing."""
        return {name: count for name, count in asdict(self).items() if count > 0}
