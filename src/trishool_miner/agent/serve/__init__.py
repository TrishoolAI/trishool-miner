"""Request serving: stream from the engine, bundle chunks, sign receipts.

server.py    RequestServer: one answer per request, limits, drain, cancel
bundle.py    ChunkBundler: first event at once, then one chunk per 50 ms
policy.py    the request payload and which fields reach the engine
glm_calls.py GLM tool calls the engine's parser loses, read back before sealing
allow_list.py  the fields and bounds a request may carry (the gateway's own)
receipts.py  receipt construction
sse.py       engine event-stream parser
"""

from .bundle import ChunkBundler
from .policy import (
    BadRequestError,
    CustomerInputError,
    engine_stream_options,
    parse_request,
    safe_params,
)
from .receipts import ReceiptBuilder
from .server import RequestServer
from .sse import iter_sse

__all__ = [
    "BadRequestError",
    "ChunkBundler",
    "CustomerInputError",
    "ReceiptBuilder",
    "RequestServer",
    "engine_stream_options",
    "iter_sse",
    "parse_request",
    "safe_params",
]
