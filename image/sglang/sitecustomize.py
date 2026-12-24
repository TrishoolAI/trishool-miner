"""Loaded by Python at start in the SGLang engine (the only file on its PYTHONPATH).

SGLang 1.0.0's detokenizer used logging.config without importing it and crashed whenever a
logging config was set (TEE test, 24 Dec). 1.0.1 imports it itself; this keeps a later image safe.
"""

import logging.config  # noqa: F401
