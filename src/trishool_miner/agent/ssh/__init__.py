"""Engineer SSH access over the box's dial-out line."""

from __future__ import annotations

from trishool_miner.agent.ssh.config import SendFn, SshConfig
from trishool_miner.agent.ssh.gateway import SshGateway

__all__ = ["SendFn", "SshConfig", "SshGateway"]
