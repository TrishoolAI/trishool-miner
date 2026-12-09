"""Every `status` step the box sends, in one table (loud steps, 9 Dec 2026): the heartbeat word it
shows while Draining or Updating (None: the heartbeat names no step) and what it means. The
heartbeat words are fixed by the protocol (HEARTBEAT_STEPS). A test fails on any step the agent
sends that is not here, and on any step here that the protocol doc's table does not list."""

STATUS_STEPS: dict[str, tuple[str | None, str]] = {
    "switching_model": ("finishing_requests", "draining answers before a model switch"),
    "proof": (None, "sending the hardware proof for a load"),
    "unloading_old_model": ("unloading", "stopping the engine before deleting its model"),
    "deleting_old_model": ("deleting", "deleting old model folders to make room"),
    "old_model_deleted": ("deleting", "old model folders gone; detail.bytes_freed"),
    "delete_verified": ("deleting", "the deleted folders are gone and the room is measured"),
    "delete_verify_failed": (
        "deleting",
        "the delete check failed; error_code says why (folder_still_there fails the load)",
    ),
    "checking": ("checking_files", "checking file hashes"),
    "downloading": ("downloading", "downloading weights"),
    "download_resuming": ("downloading", "a file resumes from its last byte"),
    "retrying_file": ("downloading", "a file failed its hash and downloads once more"),
    "download_stalled": (
        "downloading",
        "no bytes for 5 min; asking a new grant once (10 min fails)",
    ),
    "ready": (None, "wenc weights downloaded and checked"),
    "weights_verified": ("loading", "Hugging Face files and root match"),
    "weights_reused": ("loading", "files already on the box; nothing downloaded"),
    "engine_starting": ("loading", "the engine is starting"),
    "engine_adopted": ("loading", "an engine still running from before is taken over"),
    "engine_settings": ("loading", "the engine restarts with new settings"),
    "engine_restart": ("loading", "the engine restarts (order or self-heal)"),
    "engine_ready": (None, "the engine serves; state active"),
}


def heartbeat_step(status_step: str) -> str | None:
    found = STATUS_STEPS.get(status_step)
    return found[0] if found else None
