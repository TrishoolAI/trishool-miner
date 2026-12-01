"""Request serving: stream from the engine, bundle chunks, sign receipts.

server.py    RequestServer: one answer per request, limits, drain, cancel
bundle.py    ChunkBundler: first event at once, then one chunk per 50 ms
policy.py    the request payload, tier check, system policy, safe parameters
receipts.py  receipt construction
sse.py       engine event-stream parser
"""

from .bundle import ChunkBundler
from .policy import (
    BadRequestError,
    engine_stream_options,
    parse_request,
    safe_params,
    tier_allowed,
    with_system_policy,
)
from .receipts import ReceiptBuilder
from .server import RequestServer
from .sse import iter_sse

__all__ = [
    "BadRequestError",
    "ChunkBundler",
    "ReceiptBuilder",
    "RequestServer",
    "engine_stream_options",
    "iter_sse",
    "parse_request",
    "safe_params",
    "tier_allowed",
    "with_system_policy",
]
