#!/bin/sh
# Training container start (training design §5.3): runs OpenSSH as the training user once the agent
# has written this job's host key and certificate, and starts it again when they change (a new
# job). Runs under compose's init, which reaps what the users leave behind.
set -eu
ACCESS=/run/trishool-training
CERT="$ACCESS/ssh_host_ed25519_key-cert.pub"
LOG=/run/trishool-training-log/sshd.log
mkdir -p "$HOME"

stamp() { cksum < "$CERT" 2>/dev/null || echo none; }

while :; do
    until [ -s "$CERT" ] && [ -s "$ACCESS/ssh_host_ed25519_key" ]; do sleep 1; done
    started=$(stamp)
    /usr/sbin/sshd -D -f /etc/trishool/sshd_config -E "$LOG" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 1
        if [ "$(stamp)" != "$started" ]; then
            kill "$pid"  # open sessions keep running; only new logins wait for the new key
            break
        fi
    done
    wait "$pid" || true
done
