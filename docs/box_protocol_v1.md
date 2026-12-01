# Box wire protocol, version 1

The contract between a sealed box (the miner side) and the Trishool platform. Each side
implements it in its own repository. This repository holds the box side
(`src/trishool_miner/protocol`) and the test vectors, `tests/vectors/box_protocol_v1.json`,
which the platform side checks its implementation against. A change to this file or to the
vectors is a protocol change; a breaking change is a new version.

This file is public: it holds no platform internals.

## Transport

- The box dials out: `wss://<platform host>/v1/box/connect`. A box never opens a port.
- One WebSocket per box. Each frame is one text message holding one JSON envelope.
- A box accepts frames up to 16 MiB (evidence bundles and weight manifests are the largest).
- The box sends a WebSocket ping every 20 s. A box that cannot connect within 15 s gives up
  that attempt and redials.

## Envelope

```json
{"v":"trishool-line-v1","type":"heartbeat","seq":3,"ts":1780000003,"conn":"AAECAwQFBgcICQoLDA0ODw","body":{…},"sig":"…"}
```

| Field | Rule |
|---|---|
| `v` | the text `trishool-line-v1` |
| `type` | one of the messages below, valid only in its direction |
| `seq` | integer ≥ 0; each sender counts up from 1 and the receiver accepts only a larger value than the last it saw on this connection |
| `ts` | integer, milliseconds since the Unix epoch (UTC), the sender's clock |
| `conn` | the connection id the box chose in `hello`; every message in both directions carries it, and a receiver drops a message whose `conn` differs |
| `body` | a JSON object whose fields are those of the message type |
| `sig` | Ed25519 signature, unpadded base64url |

**Signed bytes.** `sig` signs the ASCII bytes `trishool-line-v1\n` followed by the canonical
JSON of the envelope without `sig`. Canonical JSON is RFC 8785 (JCS): keys sorted by their
UTF-16 code units, no whitespace, strings escaped only where JSON requires it (`\b \t \n \f \r \" \\`,
other control characters as lower-case `\u00xx`), integers as plain digits, other numbers as
ECMAScript `Number::toString`. Lone surrogates are refused. Envelopes carry integers, not
floats; free-form objects inside bodies (engine chunks, evidence) may contain any JSON number.

**Encoding.** Public keys (32 raw bytes) and signatures are unpadded URL-safe base64, decoded
strictly (no padding, no other alphabet). Hashes in `report_data`, `sha256` and similar fields
are lower-case hex.

**Checks, in order.** A receiver drops a frame, without answering, when: it is not a JSON
object (`malformed`); `v` differs (`bad_version`); `sig` is missing (`unsigned`); a field has the
wrong type, or `seq` is negative or not an integer (`malformed`); the signature does not verify
over the exact received contents (`bad_signature`); `conn` differs from the expected one
(`wrong_conn`); the type is not allowed in this direction (`type_not_allowed`); `ts` is more
than 300 s from the receiver's clock when the receiver checks skew (the box does; `stale_seq`);
`seq` is not larger than the last accepted (`stale_seq`). Only then is the body parsed.

**Bodies are strict.** A body with a missing field, an extra field or a field of the wrong
type is dropped.

## Keys

| Key | Held by | Signs |
|---|---|---|
| Session key (Ed25519) | the box, made at boot, in memory only | every message the box sends; its public key is in `hello` |
| Key-exchange key (X25519) | the box, made at boot | nothing; the platform wraps weight keys to it |
| Control key (Ed25519) | the platform | every message the platform sends, and each weights manifest (`manifest_sig`) |

The box knows the control public key from its release configuration and trusts nothing signed
by another key. The platform learns the session key from `hello` and verifies the box's messages
against it. A **key id** is `ed25519:` plus the first 32 hex characters of SHA-256 of the raw
public key (the receipt's `session_key_id`).

## Messages

Box messages are signed by the session key, platform messages by the control key.

### Box to platform

| Type | Body |
|---|---|
| `hello` | `miner_key`, `box_release_id`, `patch_id?`, `declared_profile?`, `session_pubkey` (b64url Ed25519), `kex_pubkey` (b64url X25519), `agent_version`, `server_id_hint?`, `conn_id` (b64url of 16 random bytes; equals `conn`), `host_key?` (SSH host public key, OpenSSH text) |
| `evidence` | see [Evidence](#evidence) |
| `heartbeat` | `state`, `load {in_flight, queue}`, `engine {ready, model_release_id?}`, `gpu_health?` (list of `{index, xid_errors, ecc_errors, throttle_reasons[], temp_c?, power_w?, mem_used_mib?}`), `beat` (counts up from 1) |
| `chunk` | `request_id`, `index` (0, 1, 2… per request), `data` (one OpenAI `chat.completion.chunk` object) |
| `done` | `request_id`, `receipt` (see [Receipts](#receipts)), `usage {prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details {cached_tokens}}` |
| `error` | `request_id?`, `code`, `message` (never contains prompt or answer text) |
| `status` | `state`, `step?`, `detail?`, `error_code?` |
| `ssh_data` | `session_id`, `data` (b64url) |
| `ssh_close` | `session_id`, `reason?` |
| `ssh_recording` | `session_id`, `part` (0, 1, …), `final`, `data` (b64url chunk of asciicast v2 lines) |

`?` marks a field that may be `null`; it is still present. `miner_key` is the box's Miner Key
(`trmk_…`), a secret that identifies the miner; it travels only inside the TLS line and is never
logged.

### Platform to box

| Type | Body |
|---|---|
| `challenge` | `challenge_id`, `challenge` (b64url, exactly 32 bytes), `expires_at` (ms), `purpose` (`admission`, `recheck`, `load_model`), `server_id?`, `model_release_id?`, `miner_key_id?`, `hotkey?` |
| `admitted` | `server_id`, `state`, `attestation_id`, `recheck_after_s?`, `hotkey`, `miner_key_id` |
| `refused` | `failed_check`, `reason` |
| `load_model` | `model_release_id`, `manifest`, `manifest_sig` (b64url), `challenge` (a `challenge` body with purpose `load_model`) |
| `weights_key` | `model_release_id`, `wrapped_key {epk, nonce, ct}` (all b64url) |
| `drain` | `reason`, `deadline_s` (default 900, at most 900) |
| `restart_engine` | `reason` |
| `recheck` | the `challenge` body with `purpose` `recheck` |
| `request` | `request_id`, `model`, `params` (object), `messages` (list of objects), `tier` (`blue` or `red`), `client_nonce?`, `received_at?` (ms) |
| `ssh_open` | `session_id`, `cert_hint?` |
| `ssh_data`, `ssh_close` | as above |

`manifest` is `{model_release_id, files [{path, size, sha256, chunks}], chunk_size,
ciphertext_base_url, engine_settings}`; `manifest_sig` is the control key's signature over the
RFC 8785 bytes of the manifest.

## Joining

```
box                                         platform
 │ dial, hello (session key; conn_id) ──▶   Miner Key known? one line per session key?
 │                                    ◀──   challenge (purpose admission)
 │ evidence ───────────────────────▶        report_data, hardware, weights hashes
 │                                    ◀──   admitted   or   refused, close 4403
 │ heartbeat every 15 s  ──────────▶
```

- The box makes a fresh `conn_id` for every connection and signs `hello` with its session key.
  The platform verifies `hello` against the `session_pubkey` inside it.
- A box reconnecting with the same session key (no reboot) sends `server_id_hint` and goes
  through the same challenge and evidence steps.
- The box waits at most 30 s for the `challenge` and 120 s for `admitted` or `refused`; after
  that it drops the connection and redials.
- A `challenge` older than its `expires_at`, with a `challenge_id` or 32 challenge bytes the box
  already answered, or with the wrong `purpose`, is not answered (`challenge_expired`,
  `challenge_reused`, `bad_challenge`, `bad_challenge_purpose`).
- `refused.failed_check` names the check that failed, for example `miner_key`,
  `one_line_per_box`, `challenge`, `session_key`, `kex_key`, `binding`, `server_id`,
  `model_release_id`, `report_data`, `cpu_report_data`, `gpu_evidence`, `weights`,
  `rtmr3_mismatch`. The platform closes with code 4403 and the check name as reason.
  A refused box backs off like any failed attempt (see reconnecting).

### Evidence

Body of `evidence`:

`challenge_id`, `purpose`, `report_data` (hex), `session_pubkey`, `kex_pubkey`, `miner_key_id`,
`hotkey`, `server_id?`, `model_release_id?`, `cpu {quote (hex), event_log, vm_config?, tpm?, raw?}`,
`gpus [{index, evidence}]`, `gpu_raw?`, `gpu_inventory [{index, name, uuid, memory_mib, cc_mode?}]`,
`weight_hashes {manifest_hash?, files {path: sha256}}`, `served_model?`, `break_glass`.

**Binding.** The hardware proofs must contain a value that depends on the challenge, the
session key and the identities, so a captured proof cannot be replayed on another session:

```
field(x)      = 4-byte big-endian length of x, then x
report_data   = SHA-256( field("trishool-report-data-v1") || field(challenge, 32 bytes)
                || field(session_pubkey, 32 bytes) || field(miner_key_id) || field(hotkey)
                || field(server_id or "none") || field(model_release_id or "none") )
TDX report_data (64 bytes) = report_data || 32 zero bytes
GPU nonce (32 bytes)       = SHA-256( "trishool-gpu-nonce-v1" || report_data )
```

Text fields are UTF-8. `miner_key_id`, `hotkey`, `server_id` and `model_release_id` come from
the challenge when it carries them, otherwise from what the box learned at admission. The box
refuses to answer when it has no `miner_key_id` or `hotkey` (`missing_binding`).

## Heartbeats

After `admitted` the box sends `heartbeat` every 15 s (configurable). `beat` counts up from 1.
GPU health is attached on every 4th beat.The platform sends `recheck` at intervals it chooses (`recheck_after_s` hints at it); the box
answers with a fresh `evidence` within 60 s or reports `recheck_timeout`.

## Control messages

The box acts only on control messages signed by the control key on this connection.

- `drain`: stop accepting requests (new ones get `error` `draining`), let running ones finish
  until `deadline_s`, then interrupt them (receipt outcome `interrupted`). The box reports
  `status` with state `draining`.
- `restart_engine`: restart the engine, reporting `status` `starting` then back to its prior
  state, or `failed` with `error_code`.
- `recheck`: answered with `evidence`.
- `load_model`: the box verifies `manifest_sig`; answers with `evidence` for the supplied
  challenge (purpose `load_model`); unless the same release is already serving, waits up to 120 s
  for `weights_key`; downloads and hash-checks the ciphertext, decrypts, starts the engine, then
  reports `status` `active`. Any failed check ends in `status` with an `error_code` and the box
  does not serve (it fails closed).
- `weights_key`: the data key for a release, wrapped to the box's `kex_pubkey`:
  `epk` is an ephemeral X25519 public key; the key-encryption key is
  `HKDF-SHA256(X25519(epk, box_kex), salt = epk || box_kex_pub, info = "trishool-weights-key-v1|" || model_release_id)`;
  `ct` is AES-256-GCM of the data key under that key with the 12-byte `nonce` and
  `model_release_id` as associated data. A `weights_key` nobody is waiting for is ignored.

`status.state` is one of `booted`, `hardware_verified`, `starting`, `active`, `draining`,
`failed`. `step` and `error_code` are short machine words; `detail` never holds prompts.

## Requests, streaming and receipts

- `request` is served only when the box is `active` and not draining; otherwise `error` with
  `not_serving` (or `draining`, `not_admitted`).
- If `tier` is not allowed by the release's engine settings the box answers at once with a
  `done` whose receipt has outcome `policy_refused` and zero output tokens.
- The box builds the engine request itself: it forwards only a fixed set of parameters
  (`temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `stop`, `seed`, `tools`,
  `tool_choice`, `response_format`, `presence_penalty`, `frequency_penalty`, `logprobs`,
  `top_logprobs`), forces `n` to 1, forces `"stream": true` with usage on the last event, and
  may prepend a system message that the release defines per tier.
- Every engine event is forwarded as one `chunk`, numbered from 0, in order. The engine's
  `[DONE]` is not sent; `done` ends the answer.
- `done` carries the signed receipt and the usage the engine reported. If the engine reported
  none, the box counts output deltas and reports zero input tokens.
- Limits: 60 s to the first token and 600 s in total; beyond either, the answer ends with outcome
  `interrupted` (or `error` with `engine_unavailable` if nothing was produced).
- `error.code` for requests: `not_serving`, `draining`, `not_admitted`, `engine_unavailable`,
  `context_length_exceeded`, `bad_request`, `internal_error`. Box-level problems use `error`
  without `request_id`, for example `recheck_timeout`, `report_data_mismatch`,
  `dstack_unavailable`, `gpu_attestation_unavailable`.
- Prompts and completions are never logged or stored by the box; only counts and metadata.

### Receipts

A receipt is a JSON object signed by the session key. Fields (all present):

| Field | Type |
|---|---|
| `v` | `trishool-receipt-v1` |
| `receipt_id`, `request_id`, `server_id`, `worker_id`, `attestation_id`, `box_release_id`, `model_release_id`, `weights_manifest_hash` | string |
| `session_key_id` | key id of the signing session key |
| `client_nonce`, `patch_id`, `toploc_commitment` | string or `null` (`client_nonce` at most 64 bytes UTF-8) |
| `tokens` | `{input, cached_input, output}` integers ≥ 0 |
| `times` | `{received_at, first_token_at (or null), finished_at}` ms |
| `outcome` | `completed`, `interrupted`, `policy_refused` |
| `finish_reason` | `stop`, `length`, `tool_calls`, or `null` (required for `completed`) |
| `sig` | signature over `trishool-receipt-v1\n` plus the canonical JSON of the receipt without `sig` |

A verifier checks, in order and reporting the first failure: **format** (exact field set and
types, a `completed` receipt has a `finish_reason` and a first token), **signature** (the key id
matches the session key admitted for `attestation_id`, and the signature verifies), **attestation**
(an admission record exists for `attestation_id` with that session key and verdict `pass`, admitted
before `received_at`, not revoked before `finished_at`, and its stored `report_data` equals the
recomputed [binding](#evidence)), **release** (the box and model releases are on the approved
list), **sanity** (`received_at ≤ first_token_at ≤ finished_at`, no negative counts, no output
tokens on `policy_refused`).

## SSH over the line

Engineers reach a box through the line; the box has no listening port.

- `ssh_open {session_id}`: the box starts an SSH session (its own SSH server on a private
  socket, host key sent as `hello.host_key`). At most a fixed number of sessions run at once;
  beyond that the box answers `ssh_close` with reason `too_many_sessions`. A repeated
  `session_id` is ignored.
- `ssh_data` flows both ways, bytes in unpadded base64url. Messages of one session are handled
  in order.
- `ssh_close` ends a session from either side; unknown sessions are ignored. When the line drops,
  all sessions close.
- Access needs a certificate from the platform's SSH CA. Everything a session shows is recorded
  and uploaded as `ssh_recording` parts (`part` counts up from 0, `final` marks the last).

## Keepalive, reconnecting and the watchdog

- A box dials again without being told. Delay before attempt *n* of consecutive failures:
  `min(1 s · 2^(n−1), 60 s)`, each randomised by ±20 %. After an admitted line drops, the first
  redial comes after about 1 s. After 3 failures on the main URL the box tries the backup URL (if
  configured), then alternates every 3 failures.
- `seq` counts up for the whole life of the box process, across connections; `conn` and the
  platform's own counter start fresh on each connection.
- Line-down watchdog: the time since the line was last up is stored on disk with the kernel boot
  id. After 5 minutes down the agent process restarts; after 15 minutes the box reboots itself.
  A reboot clears the stored time, so a box cannot reboot in a loop.

## Closing

The platform closes a line with a WebSocket close code and a reason naming why. A refusal uses
4403. A box redials after any close, whatever the code.

## Test vectors

`tests/vectors/box_protocol_v1.json` holds, all from fixed test keys (private key = SHA-256 of
`trishool line protocol v1 test <name>`; test keys only, never used in a release):

- `keys`: public keys and key ids.
- `canonical_json`: inputs with the exact canonical text (key order, escapes, numbers).
- `valid_envelopes`: signed envelopes for `hello`, `challenge`, `heartbeat`, `request` and `done`
  (with a receipt), with canonical text and signing input. Ed25519 is deterministic, so an
  implementation must reproduce each `sig` exactly.
- `invalid_envelopes`: frames to refuse, with the reason code.
- `report_data`: binding inputs with the expected `report_data`, TDX report data and GPU nonce.
- `receipt`: a signed receipt with its canonical text and signing input.
