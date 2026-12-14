"""Every `status` step the box sends, in one table (loud steps, 9 Dec 2026): the heartbeat word it
shows while Draining or Updating (None: the heartbeat names no step) and what it means. The
heartbeat words are fixed by the protocol (HEARTBEAT_STEPS). A test fails on any step the agent
sends that is not here, and on any step here that the protocol doc's table does not list."""

STATUS_STEPS: dict[str, tuple[str | None, str]] = {
    "switching_model": ("finishing_requests", "draining answers before a model switch"),
    "draining": ("finishing_requests", "a plain drain: answers finish, no switch follows"),
    "proof": (None, "sending the hardware proof for a load"),
    "unloading_old_model": ("unloading", "stopping the engine before deleting its model"),
    "deleting_old_model": ("deleting", "deleting old model folders to make room"),
    "old_model_deleted": ("deleting", "old model folders gone; detail.bytes_freed"),
    "delete_verified": ("deleting", "the deleted folders are gone and the room is measured"),
    "delete_verify_failed": (
        "deleting",
        "the delete check failed; error_code says why (folder_still_there fails the load)",
    ),
    "making_room": ("deleting", "the order needs room: old model folders will go"),
    "checking_disk": ("checking_files", "checking the hashes of files already on disk"),
    "downloading": ("downloading", "downloading weights"),
    "download_resuming": ("downloading", "a file resumes from its last byte"),
    "retrying_file": ("downloading", "a file failed its hash and downloads once more"),
    "download_stalled": (
        "downloading",
        "no bytes for 5 min; asking a new grant once (10 min fails)",
    ),
    "verifying": ("checking_files", "Hugging Face files downloaded; checking the root"),
    "ready": (None, "wenc weights downloaded and checked"),
    "weights_verified": ("verifying", "Hugging Face files and root match"),
    "weights_reused": ("verifying", "files already on the box; nothing downloaded"),
    "engine_starting": ("engine_starting", "the engine is starting"),
    "engine_adopted": ("engine_starting", "an engine still running from before is taken over"),
    "engine_settings": ("engine_starting", "the engine restarts with new settings"),
    "engine_restart": ("engine_starting", "the engine restarts (order or self-heal)"),
    # Vectors rev 12 retire the heartbeat word `loading`; a take-back starts nothing but the
    # nearest live word is engine_starting (its row still says loading: asked of the platform).
    "returning": ("engine_starting", "going back to the kept release its engine still serves"),
    "engine_up": ("engine_starting", "the engine is ready and its health probe passed"),
    "warm_up": (
        "engine_starting",
        "a warm-up try runs (detail.attempt; detail.elapsed_ms in repeats); only after engine_up",
    ),
    "warm_up_cut": (
        "engine_starting",
        "a warm-up try was cut (detail.attempt, after_ms, reason timeout|unreachable)",
    ),
    "warmed_up": ("engine_starting", "the engine answered its warm-up (detail.attempt, took_ms)"),
    "engine_ready": (None, "the engine serves; state active"),
    "engine_swap": ("engine_starting", "v1 box: the launcher swaps the engine to a release"),
    "engine_rolled_back": (None, "v1 box: a new release failed; the kept engine serves again"),
    "engine_rollback_failed": (None, "v1 box: the rollback failed too; state failed"),
    "training_open": (None, "v1 box: training is open, the engine stopped; state training"),
    "training_closed": ("engine_starting", "v1 box: training recreated; the engine starts again"),
    "engine_restarted": (None, "the engine crashed while serving and came back by itself; active"),
    "serving": (None, "state active, nothing in progress"),
    "idle": (None, "state hardware_verified: proven, no model"),
}


def heartbeat_step(status_step: str) -> str | None:
    found = STATUS_STEPS.get(status_step)
    return found[0] if found else None
