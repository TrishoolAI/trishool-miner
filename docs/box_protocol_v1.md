# Box wire protocol, version 1

The contract between a sealed box (the miner side) and the Trishool platform. Each side
implements it in its own repository; neither imports the other's code. Both check their
implementation against the same test vectors, `tests/vectors/box_protocol_v1.json`, kept
identical in both repositories. A change to this file or the vectors is made in both
repositories in the same week; a breaking change is a new version.

This file is public: it holds no platform internals.

## Transport

- The box dials out: `wss://<platform box host>/v1/box/connect`. Boxes never open a port.
- One WebSocket per box. Each frame is one text message holding one JSON envelope.
- Frames are at most 1 MiB.

## Envelope

```json
{"v": 1, "type": "heartbeat", "seq": 3, "body": {"in_flight": 2}, "sig": "…"}
```

| Field | Rule |
|---|---|
| `v` | `1` |
| `type` | one of the messages below, sent only in its listed direction |
| `seq` | integer ≥ 1, strictly increasing per sender on one line |
| `body` | exactly the listed fields, each of the listed type; no extra fields |
| `sig` | Ed25519 signature over the canonical bytes |

- **Canonical bytes**: the envelope without `sig`, serialised as JSON with keys sorted,
  no spaces (`,` and `:` separators) and UTF-8 text (non-ASCII is not escaped).
- **No floats anywhere.** They have no single canonical text. Numbers are integers;
  a customer request body travels as a JSON *string* in `payload`.
- **Encoding**: public keys (32 raw bytes) and signatures are unpadded URL-safe base64.
- Field types: `int` (integer ≥ 0, not a boolean), `str`, `bool`, `object` (JSON object).

## Keys

| Key | Held by | Signs |
|---|---|---|
| Session key | the box, made at boot, in memory only | every box message, starting with `hello`, which carries its public key |
| Control key | the platform | `challenge`, `admitted`, `refused`, `order` |
| Line key | the platform, one per line | `request`, `cancel`; its public key arrives in `admitted` (signed by the control key) |

The box knows the control key's public key from its release. It obeys nothing signed by any
other key.

## Messages

| Type | From | Body |
|---|---|---|
| `hello` | box | `miner_key: str`, `release: str`, `session_key: str`, `declared: object` |
| `challenge` | platform | `nonce: str`, `expires_at: int` (ms since the Unix epoch, UTC) |
| `evidence` | box | `nonce: str`, `evidence: object` |
| `admitted` | platform | `server_id: str`, `line_key: str`, `heartbeat_s: int` |
| `refused` | platform | `code: str` |
| `heartbeat` | box | `in_flight: int` |
| `request` | platform | `request_id: str`, `payload: str` |
| `chunk` | box | `request_id: str`, `index: int` (0, 1, 2… per request), `data: str` |
| `done` | box | `request_id: str`, `receipt: object` |
| `failed` | box | `request_id: str`, `code: str` |
| `cancel` | platform | `request_id: str` |
| `order` | platform | `order_id: str`, `action: str`, `args: object`, `to: str`, `expires_at: int` |
| `order_result` | box | `order_id: str`, `ok: bool`, `code: str` |

## Joining

```
box                                   platform
 │ hello (signed by session key)  ──▶  limits, signature, Miner Key, miner checks
 │                               ◀──  challenge (60 s)
 │ evidence (proof binding nonce
 │   and session key)            ──▶  hardware check
 │                               ◀──  admitted  or  refused + close
```

- `hello` must arrive within 5 s of connecting.
- `evidence` must answer this challenge's `nonce` before `expires_at`.
- A box that reconnects with the same session key (no reboot) still gets a `challenge` and
  answers it with an `evidence` frame for that nonce, signed by its session key. The
  platform then checks only the nonce and the signature, not the hardware, so the box may
  send `evidence: {}`. This stops a captured `hello` being replayed. After a reboot the box
  has a new session key and gets the full check.
- Then the box sends a `heartbeat` every `heartbeat_s` seconds (15).

## Keepalive

Besides `heartbeat` messages, both sides use WebSocket pings: each sends one every 20 s and
treats the line as dead only if its pong is more than 30 s late. A box must answer pings
promptly and must not use a shorter pong timeout than 30 s, or one slow pong on a long network
path drops a healthy line.

## Reconnecting

A line can drop at any time: network trouble, a platform restart (close `1012`), or a slow
handshake. The box dials again without being told, waiting a random 1 s up to 1, 2, 4, 8,
then at most 10 s between tries, so that many boxes don't all redial at once. It uses the same
session key until it reboots, so it comes back as the same server after answering a fresh
`challenge`. A refusal (`4401`, `4403`) is not retried in a loop: the reason has to change first.

## Codes a box may send

- `failed.code`: `engine_error`, `context_too_long`, `overloaded`, `cancelled`,
  `interrupted`, `policy_refused`. Any other value is treated as `box_error`.
- `order_result.code`: `ok`, `busy`, `unknown_model`, `weights_hash_mismatch`,
  `engine_error`, `refused`.

## Limits after joining

The platform may close a line that sends more than about 200 frames per second
(`4429 too_many_frames`). It may also stop an answer that grows too large, or that nobody
is reading any more, by sending `cancel` for it.

## Orders

`action` is one of `drain`, `load_model`, `restart_engine`, `recheck`. The box obeys an
order only if all of these hold, and otherwise refuses it and does nothing:

1. signed by the control key;
2. `to` equals the box's own session public key;
3. not expired: `now ≤ expires_at`, and `expires_at − now ≤ 60 000` ms;
4. its `order_id` has not been seen before.

A `recheck` carries `args.nonce`; the box answers with a fresh `evidence` for it.

## Closing

The platform closes a line with a WebSocket close code and a reason naming why:

| Code | Reasons |
|---|---|
| 1000 | `drained`, `drain_cap` |
| 1011 | `internal_error` (try again later) |
| 1012 | the platform is restarting (reconnect) |
| 4400 | malformed or unexpected frames (`bad_frame`, `bad_field`, `unknown_type`, `out_of_order`, …) |
| 4401 | `bad_signature`, `bad_key`, `unknown_key`, `session_mismatch` |
| 4403 | refused by a check (the reason is the `refused` code) |
| 4408 | `hello_timeout`, `evidence_timeout`, `heartbeat_timeout`, `recheck_timeout` |
| 4409 | `second_line`, `replaced` |
| 4429 | `too_many_connects`, `too_many_hellos`, `too_many_failed_keys`, `busy`, `too_many_frames` |

## Test vectors

`tests/vectors/box_protocol_v1.json` holds:

- `public_keys`: three test keys. Each private key is the SHA-256 of the text
  `trishool box protocol v1 test <name>`. These are test keys only and are never used in a
  release.
- `valid`: one signed frame per message type, with its canonical bytes and the key that
  signed it. Ed25519 is deterministic, so each side can reproduce the exact `sig` of the
  messages it sends.
- `invalid`: frames each side must refuse, with the refusal code.
