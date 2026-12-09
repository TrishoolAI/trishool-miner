"""Update steps: the step a Draining or Updating box names in its heartbeat, from the step of
its latest `status`. The heartbeat words are fixed by the protocol (HEARTBEAT_STEPS); a status
step with no heartbeat word (the proof before a load) leaves the heartbeat without one."""

STATUS_TO_STEP = {
    "switching_model": "finishing_requests",
    "unloading_old_model": "unloading",
    "deleting_old_model": "deleting",
    "old_model_deleted": "deleting",
    "delete_verified": "deleting",
    "delete_verify_failed": "deleting",
    "downloading": "downloading",
    "download_resuming": "downloading",
    "retrying_file": "downloading",
    "download_stalled": "downloading",
    "checking": "checking_files",
    "weights_verified": "loading",
    "weights_reused": "loading",
    "engine_starting": "loading",
    "engine_restart": "loading",
    "engine_settings": "loading",
    "engine_adopted": "loading",
}


def heartbeat_step(status_step: str) -> str | None:
    return STATUS_TO_STEP.get(status_step)
