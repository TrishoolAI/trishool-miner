"""Real SGLang lines from the TEE test of 24 Dec (SGLang 1.0.0, our logging config):
start-up of a Qwen3-1.7B server and the deliberate crash cases. Test data only."""

STARTUP = [
    "[2026-12-24 00:27:50 MainProcess] INFO [engine.py:1256] server_args={'model_path': "
    "'/weights/rel', 'tokenizer_mode': 'auto'}",
    "[2026-12-24 00:28:00 Process-1] INFO [bootstrap.py:114] Init parallel begin.",
    "[2026-12-24 00:28:05 Process-1] INFO [model_runner.py:1375] Load weight begin. "
    "avail mem=77.79 GB",
    "Multi-thread loading shards:   0% Completed | 0/2 [00:00<?, ?it/s]",
    "Multi-thread loading shards:  50% Completed | 1/2 [00:00<00:00,  1.89it/s]",
    "Multi-thread loading shards: 100% Completed | 2/2 [00:00<00:00,  3.78it/s]",
    "[2026-12-24 00:28:29 Process-1] INFO [model_runner.py:1483] Load weight end. "
    "elapsed=23.30 s, type=Qwen3ForCausalLM, avail mem=74.52 GB, mem usage=3.28 GB.",
    "[2026-12-24 00:28:30 Process-1] INFO [memory_pool.py:2052] KV Cache is allocated. "
    "dtype: torch.bfloat16, #tokens: 573712, K size: 30.64 GB, V size: 30.64 GB",
    "[2026-12-24 00:28:30 Process-1] INFO [kv_cache_configurator.py:642] Memory pool end. "
    "avail mem=13.08 GB",
    "[2026-12-24 00:28:30 Process-1] INFO [cuda_graph_setup.py:727] Capture target prefill CUDA "
    "graph begin. backend=breakable, num_tokens=[4, 8, 12, 16]",
    "Capturing prefill shape (num_tokens=8192 avail_mem=12.96 GB):   0%|          | 0/58 "
    "[00:00<?, ?it/s]",
    "Capturing prefill shape (num_tokens=960 avail_mem=11.67 GB):  36%|███▌      | 21/58 "
    "[00:27<00:06,  5.63it/s]",
    "[2026-12-24 00:29:01 Process-1] INFO [cuda_graph_setup.py:738] Capture target prefill CUDA "
    "graph end. elapsed=30.77 s, mem usage=0.89 GB, avail mem=12.07 GB.",
    "[2026-12-24 00:29:01 Process-1] INFO [cuda_graph_setup.py:826] Capture target decode CUDA "
    "graph begin. backend=full, num_tokens_per_req=1, avail mem=12.07 GB",
    "  0%|          | 0/36 [00:00<?, ?it/s]",
    "Capturing batches (bs=256 avail_mem=12.07 GB):   3%|▎         | 1/36 [00:00<00:20,  1.71it/s]",
    "[2026-12-24 00:29:05 Process-1] INFO [scheduler.py:1346] max_total_num_tokens=573712, "
    "chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=4096, "
    "context_len=8192, available_gpu_mem=12.02 GB",
    "[2026-12-24 00:29:05 MainProcess] INFO [engine.py:1176] Engine startup timings (s): "
    "load_weight=23.30, kv_cache_allocation=0.48, scheduler_e2e=65.70",
    "[2026-12-24 00:29:05] INFO:     Uvicorn running on http://127.0.0.1:30000 "
    "(Press CTRL+C to quit)",
    "[2026-12-24 00:29:19 MainProcess] INFO [http_server.py:2621] The server is fired up and "
    "ready to roll!",
]

CONTEXT_TOO_LONG = (
    "ValueError: Warning: User-specified context_length (4000000) is greater than the derived "
    "context_length (40960). This may lead to incorrect model outputs or CUDA errors. Note that "
    "the derived context_length may differ from max_position_embeddings in the model's config. "
    "To allow overriding this maximum, set the env var SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"
)
KV_TOO_SMALL = (
    "ValueError: Loaded weights leave no GPU memory for the KV cache under "
    "--mem-fraction-static=0.03. Raise --mem-fraction-static above 0.043 (minimum viable = 1 - "
    "available/pre = 0.0430). If using speculative decoding, draft weights are now counted."
)
KV_TOO_SMALL_EXIT = 137  # killed by SGLang's own clean-up
NOT_ENOUGH_MEMORY = "RuntimeError: Not enough memory. Please try to increase --mem-fraction-static."
UNKNOWN_FLAG = "sglang serve: error: unrecognized arguments: --no-such-flag 1"
DEAD_CHILD = (
    "[2026-12-23 23:49:16 MainProcess] ERROR [engine.py:2039] Received sigquit from a child "
    "process. It usually means the child failed."
)
