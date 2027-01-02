# Box wire protocol, version 1

The contract between a sealed box (the miner side) and the Trishool platform. Each side
implements it in its own repository; neither imports the other's code. Both check their
implementation against the same test vectors, `tests/vectors/box_protocol_v1.json`, kept
identical in both repositories. A change to this file or the vectors is made in both
repositories in the same week; a breaking change is a new version.

This file is public: it holds no platform internals.

Things marked † are additions to the draft the platform tested first; they are all collected
in [Changes from the tested draft](#changes-from-the-tested-draft). Everything unmarked is the
draft, unchanged.

## Transport

- The box dials out: `wss://<platform box host>/v1/box/connect`. Boxes never open a port.
- One WebSocket per box. Each frame is one text message holding one JSON envelope.
- The box accepts a frame up to 64 MiB, because a customer request is one message. The hub still rejects anything the box sends that is over 1 MiB.
- † After `admitted` selects `aes-256-gcm`, every later frame on that line is binary. That layout is [Encrypted line](#encrypted-line) and there is no other one. `enc: none` keeps these text frames, and only a box built with the insecure-line flag accepts it.

## Envelope

```json
{"v": 1, "type": "heartbeat", "seq": 3, "body": {"in_flight": 2}, "sig": "…"}
```

| Field | Rule |
|---|---|
| `v` | `1` |
| `type` | one of the messages below, sent only in its listed direction |
| `seq` | integer ≥ 1, strictly increasing per sender on one line |
| `body` | the listed fields, each of the listed type; no extra fields. A field marked `?` on a message may be absent; when present it must have the listed type. One exception: the platform ignores a `heartbeat` field it does not know, whatever its value, if its name matches `[a-z][a-z0-9_]{0,63}` and the body has at most 64 fields (floats stay refused everywhere), so a box newer than its hub stays connected |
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
| End-to-end key† | the box, in memory only | nothing on this line. Customers seal to the public key. It is replaced every 24 hours and on every successful model load. The previous private key still opens for one hour |
| Receipt key† | the box, made at boot, in memory only | nothing in this version. It stays for the life of the boot |
| Control key | the platform | `challenge`, `admitted`, `refused`, `order`, `weights_key`†, `hf_ticket`†, `weights_urls`†, `grant_challenge`†, `grant_refused`†, `training_keys`†, `training_host_cert`† |
| Line key | the platform, one per line | `request`, `e2e_request`†, `cancel`, `attest`†, `ssh_open`†, `ssh_data`†, `ssh_close`† on a plaintext line (`enc: none`); its public key arrives in `admitted` (signed by the control key). An encrypted line does not use it. On that line `request.sig`, `e2e_request.sig` and `attest.sig` are `""` and are not checked † |

The box knows the control key's public key from its release. It obeys nothing signed by any
other key.

## Messages

| Type | From | Body |
|---|---|---|
| `hello` | box | `miner_key: str`, `release: str`, `session_key: str`, `declared: object` |
| `challenge` | platform | `nonce: str`, `expires_at: int` (ms since the Unix epoch, UTC), `switch_evidence?: "required" | "learn"` (only to a box that declared `switch_evidence`; see [NVSwitch reports: required or learn](#nvswitch-reports-required-or-learn)) |
| `evidence` | box | `nonce: str`, `evidence: object` |
| `admitted` | platform | `server_id: str`, `heartbeat_s: int`, `nonce: str`†, `line_kex: str`†, `enc: str`†, `compress_answers: bool`†, `line_key: str` (required only when `enc` is `none`) † |
| `refused` | platform | `code: str` |
| `heartbeat` | box | `in_flight: int`, `kv_cache_pct?: int` (0–100), `queued?: int`, `gpu_errors?: int`, `gpu_slowdown_ms?: int`, `gpu_util_pct?: int` (0–100), `gpu_mem_used_mib?: int`, `gpu_mem_total_mib?: int`, `gpu_temp_c?: int`, `gpu_power_w?: int`, `gpu_throttle_thermal?: int`, `gpu_throttle_power?: int`, `gpu_ecc_errors?: int`, `gpu_xid_errors?: int`, `gpu_xid_last?: int`, `engine_started_at?: int` (unix seconds), `box_booted_at?: int` (unix seconds), `gpu_xid_source?: str` (`nvml`, `kmsg` or `none`), `frames_dropped?: int`, `engine_running?: int`, `engine_preemptions?: int`, `engine_gen_tps?: int`, `box_cpu_pct?: int` (0–100), `box_ram_used_mib?: int`, `box_disk_free_gib?: int`, `box_disk_total_gib?: int`, `disk_models?: object`†, `step?: str`†, `bytes_done?: int`†, `bytes_total?: int`†, `weights_root?: str`†, `settings_digest?: str`, `spec_drafted_tokens?: int`, `spec_accepted_tokens?: int`, `tool_requests?: int`, `tool_calls_parsed?: int`, `reasoning_replies?: int`, `blank_replies?: int`, `image_requests?: int`, `image_failed?: int`, `proofs_made?: int`, `admission?: object`, `admission_ms?: int` |
| `request` | platform | `request_id: str`, `payload: str`, `receipt?: object` (see [Receipt v2](#receipt-v2)), `time_limit_s?: int` (only to a box that declared `time_limit`; see [Answer time limit](#answer-time-limit)), `resume?: bool` (only to a box that declared `resume`; see [Resuming an answer](#resuming-an-answer)), `rules?: object` (only to a box that declared `request_gate`; see [Request gate](#request-gate)) |
| `e2e_request`† | platform | `request_id: str`, `blob: str`, `headers: object`, `trishool: object`, `receipt?: object` (see [Receipt v2](#receipt-v2)), `time_limit_s?: int` (only to a box that declared `time_limit`), `resume?: bool` (only to a box that declared `resume`), `rules?: object` (only to a box that declared `request_gate`; see [Request gate](#request-gate)). On an encrypted line `sig` is `""` and is not checked, the same rule as `request` |
| `chunk` | box | `request_id: str`, `index: int` (0, 1, 2… per request), `data: str` |
| `done` | box | `request_id: str`, `receipt: object`, `aci_receipt?: object` (see [ACI receipt](#aci-receipt-phala-format-next-to-v2)) |
| `failed` | box | `request_id: str`, `code: str`, `reason?: str`, `prompt_tokens?: int`, `cached_tokens?: int`, `retry_hint_ms?: int` (the four only beside `overloaded`; see [Admission](#admission)), `rule?: str`, `param?: str`, `limit?: int`, `got?: int`, `value?: str`, `problems?: list of object` (the six only beside `request_refused`, `rule` then always; see [Request gate](#request-gate)) |
| `cancel` | platform | `request_id: str` |
| `order` | platform | `order_id: str`, `action: str`, `args: object`, `to: str`, `expires_at: int` |
| `order_result` | box | `order_id: str`, `ok: bool`, `code: str` |
| `status`† | box | `state: str`, `step: str`, `error_code: str`, `detail: object` |
| `weights_key`† | platform | `model_release_id: str`, `epk: str`, `nonce: str`, `ct: str`, `urls?: object` (`epk`, `nonce`, `ct`), `urls_expires_at?: int` (unix milliseconds) |
| `weights_urls`† | platform | `model_release_id: str`, `urls: object` (`epk`, `nonce`, `ct`), `expires_at: int` (unix milliseconds) |
| `weights_urls_request`† | box | `model_release_id: str` |
| `grant_challenge`† | platform | `model_release_id: str`, `nonce: str`, `expires_at: int` (unix milliseconds) |
| `grant_refused`† | platform | `model_release_id: str`, `code: str` (`window_over`, `not_proven`, `release_retired`) |
| `hf_ticket`† | platform | `model_release_id: str`, `ticket: object` (`epk`, `nonce`, `ct`), `expires_at: int` (unix milliseconds) |
| `hf_ticket_request`† | box | `model_release_id: str` |
| `ssh_open`† | platform | `session_id: str`, `to?: str` (`ops` or `training`; absent = `ops`). See [Training access](#training-access-box_statetrainingrev2-training_rev-2) |
| `ssh_data`† | both ways | `session_id: str`, `data: str` (unpadded URL-safe base64 of the bytes) |
| `ssh_close`† | both ways | `session_id: str`, `reason: str` (`""` for none) |
| `ssh_window`† | platform | `session_id: str`, `bytes: int` (1 to 67 108 864). Line key, like `ssh_data`. Only for training sessions, to a box that declared training 3. See [Training flow control](#training-flow-control-box_statetrainingrev3-training_rev-3) |
| `training_keys`† | platform | `target_gen: int` (1 or more), `list_seq: int` (1 or more), `keys: object` (at most 64 entries: SSH key fingerprint → `{key, person}`), `to: str` (the box's session public key). Control key. See [Training access](#training-access-box_statetrainingrev2-training_rev-2) |
| `training_host_key`† | box | `target_gen: int` (1 or more), `host_key: str` (an `ssh-ed25519` public key) |
| `training_host_cert`† | platform | `target_gen: int` (1 or more), `cert: str` (an OpenSSH host certificate), `to: str` (the box's session public key). Control key |
| `ssh_recording`† | box | `session_id: str`, `part: int` (0, 1, 2…), `final: bool`, `data: str` (unpadded URL-safe base64) |
| `cache_report`† | box | `held: list of str`, `dropped: list of str` (each a 32-character lowercase hex fingerprint, at most 2 000) |
| `engine_log`† | box | `run: str` (8 lowercase hex), `seq: int` (1 or more), `lines: list of str` (1 to 200, each `<unix ms, 13 digits> <text>`, at most 2 100 characters). See [Engine log](#engine-log) |
| `keys`† | box | `e2e_key: str`, `not_after: int` (unix milliseconds). Sent after the end-to-end key is replaced. On an encrypted line it is sealed like any other box message |
| `attest`† | platform | `nonce: str`, `switch_evidence?: "required" \| "learn"` (only to a box that declared `switch_evidence`), `gpu_evidence?: "fresh"` (only to a box that declared `customer_gpu`; see [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)). On an encrypted line `sig` is `""` and is not checked, the same rule as `request` |
| `attest_result`† | box | either `attestation: str`, `info: str`, `gpu: str`, `keyset_digest: str`, `card: str`, `operator_attested?: object` (an operator-attested box only, with `attestation`, `info` and `gpu` all `""`; see [Operator-attested boxes](#operator-attested-boxes)), `gpu_error?: str` (`gpu_busy` or `gpu_unavailable`, only with `gpu` `""`, only to an attest that carried `gpu_evidence`; see [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)), or `error: str` alone; with either, `nonce?: str` (the attest's nonce, echoed) |

`ssh_data` and `ssh_close` sent by the box are signed by the session key; sent by the platform,
by the line key, as is `ssh_window`. Everything else follows the key table above.

## Objects inside bodies†

The envelope only says `object`. These are the shapes the free-form objects carry. Every shape
is strict: exactly these fields, no others, and no floats. A field marked `?` may be `null`;
all listed fields are always present unless a default is given.

**`hello.declared`**

| Field | Type |
|---|---|
| `max_in_flight` | int, 1 to 256 (the box declares 64 unless configured otherwise) |
| `profile?` | str, the hardware profile the miner declared |
| `kex_key` | str, unpadded base64url X25519 public key; the platform wraps weight keys to it |
| `e2e_key` | str, unpadded base64url ML-KEM-768 public key, 1184 bytes. Always present |
| `receipt_key` | str, unpadded base64url Ed25519 public key, 32 bytes. Always present |
| `host_key?` | str, the box's SSH host public key in OpenSSH text form |
| `hardware` | list of `{index: int, name: str, uuid: str, memory_mib: int, cc_mode?: str, multi_gpu_mode?: str}`. `multi_gpu_mode` is `nvidia-smi conf-compute -q`'s "Multi-GPU Mode" as printed (e.g. `Protected PCIe`), at most 64 characters; sent only when known (a hub from before 12 Dec 2026 refuses it) |
| `patch_id?` | str |
| `agent_version` | str |
| `binding?` | int; `2` = the box's `report_data` is [binding 2](#evidence-binding): it also binds the engine its launcher runs, and its evidence carries `engine`. Absent = binding 1. A TEE (dstack) box with a launcher declares 2 |
| `switch_evidence?` | int; `1` = the box takes `switch_evidence` (`required` or `learn`) in challenge, attest, recheck and load_model (see [NVSwitch reports: required or learn](#nvswitch-reports-required-or-learn)). A hub from before 13 Dec 2026 refuses it |
| `customer_gpu?` | int; `1` = the box takes `gpu_evidence: "fresh"` in `attest` and may answer `gpu_error` (see [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)). A hub from before 20 Dec 2026 refuses it |
| `served_aliases?` | int; `1` = the box takes `served_aliases` in `load_model`: other names a sealed body may give the model (see [Sealed requests](#sealed-requests)). A hub from before 23 Dec 2026 refuses it |
| `served_name_update?` | int; `1` = the box takes the `served_name_update` order and `aliases_until` in `load_model` (see [Served name update](#served-name-update)). A hub from before 26 Dec 2026 refuses it |
| `time_limit?` | int; `1` = the box ends an answer at the `request` / `e2e_request` `time_limit_s` (see [Answer time limit](#answer-time-limit)). A hub from before 26 Dec 2026 refuses it |
| `resume?` | int; `1` = the box resumes a cut answer on a `request` / `e2e_request` carrying `resume: true` (see [Resuming an answer](#resuming-an-answer)). A hub from before 26 Dec 2026 refuses it |
| `request_gate?` | int; `1` = the box checks `rules` on `request` / `e2e_request` and refuses with `failed` `request_refused` (see [Request gate](#request-gate)). A hub from before 31 Dec 2026 refuses it |

**`evidence.evidence`** (always the full object; a hub from before 7 Dec 2026 also takes `{}` on a
same-session reconnect, see Joining)

| Field | Type |
|---|---|
| `report_data` | str, hex of the 32-byte [binding](#evidence-binding) |
| `model_release_id?` | str, the release the binding names; `null` when nothing is loaded |
| `cpu` | `{quote: str (hex), event_log: str or list, vm_config?: object, tpm?: object, raw?: object}` |
| `boot_gpu_evidence?` | str, the exact JSON text of `boottime_gpu_evidence` inside the dstack Attest body: a list of one bundle `{vendor: "nvidia", format: "nvidia-nvattest-boottime-json-v1", evidence: <hex>}`. The box copies that text and does not parse it and write it back. Absent when dstack sends no record (or an empty list). A box that expects GPUs and has no record does not prove (`no_boot_gpu_evidence`). This is the GPU proof; see [GPU proof](#gpu-proof) |
| `gpus` | list; empty from a box proving by its boot record (no AttestGpu). A [PPCIe](#ppcie-proof) box sends its GPU and NVSwitch bundles here. An older box sent `{index: int, evidence: {vendor, format, evidence_json}}` per GPU |
| `gpu_inventory` | list, same shape as `declared.hardware` |
| `weight_hashes` | `{manifest_hash?: str, files: {path: sha256 hex}}`; `files` is empty until weights are on disk |
| `served_model?` | str, what the engine says it serves |
| `break_glass` | bool |
| `gpu_setup?` | object, the box's [GPU setup](#gpu-setup) self-report; only with a full GPU proof (the join, a recheck with `full_gpu`), never with a TDX-only one. Absent when the box's `TRISHOOL_GPU_SETUP` is off, and from boxes built before it |
| `engine?` | `{release_id: str, digest: str}`, binding 2 only (absent otherwise): the engine container the launcher holds, `release_id` `compose` for the compose's own engine, `digest` `sha256:<64 lowercase hex>`, both bound into `report_data`. A launcher that answers without an engine (training, an emptied box): the box does not prove (`engine_unknown`). A launcher that gives no answer in time: the binding-1 fallback below |
| `binding_fallback?` | str, binding 2 box only, with no `engine`: why this proof is [binding 1](#evidence-binding) (`launcher_timeout`, `launcher_no_answer`, or the dev drill's `fallback_drill`). Absent on every other proof |
| `switch_learning?` | object, only on a full GPU proof of a box with NVSwitches when `switch_evidence` is `learn`: `{tried, collected, error?, stopped, took_ms}` (see "PPCIe proof"). Learning data, never a reason to refuse |

Numbers from tools that print decimals are rounded to integers by the box, so no float ever
reaches the line.

#### GPU setup

What NVML itself says about the box's GPUs, read on a worker thread when the box sends a full
GPU proof. It is **unsigned** (no GPU signs it) and **learning data only**: the platform stores
it, and may compare it with the signed evidence to learn, but never refuses, admits or decides
anything on it. Only the NVIDIA-signed GPU reports decide. On by default (`TRISHOOL_GPU_SETUP`,
default `1`); switch it off once dstack reports these facts itself.

```
{"v": 1, "source": "nvml", "read_ms": 412, "driver": "580.196.07", "gpu_count": 8,
 "cc": {"environment": "production", "feature": "off", "devtools": "off",
        "multi_gpu": "protected_pcie", "ready": true},
 "gpus": [{"index": 0, "name": "NVIDIA <GPU model>", "uuid": "GPU-…",
           "serial": "1653923037162", "pdi": "7B834255D9F59F77", "module_id": 8,
           "board_part_number": "692-2G520-0200-000", "memory_mib": 81559,
           "vbios": "96.00.DB.00.02", "pci_bus_id": "00000000:04:00.0", "nvlinks_up": 18,
           "fabric": {"state": "completed", "status": 0, "clique_id": 0,
                      "cluster_uuid": "<32 hex>"}}, …],
 "nvswitch_count": 4}
```

| Field | Meaning |
|---|---|
| `cc.environment` | `production`, `simulation`, `unavailable` (NVML's CC environment) |
| `cc.feature` | `on`/`off`: the CC feature. **`off` is correct on a PPCIe box** (each GPU runs with CC off; the protection is the multi-GPU mode) |
| `cc.multi_gpu` | `none`, `protected_pcie`, `nvle`; `null` on a driver too old to say |
| `cc.ready` | the CC GPUs-ready state; `null` when NVML can't say |
| `cc` | `null` when the driver has no CC query at all |
| `gpus[].pdi` | the chip's platform data identifier, 16 upper-case hex digits; `null` when NVML can't say (driver before 580) |
| `gpus[].serial`, `gpus[].module_id` | board serial and baseboard slot; `null` when NVML can't say |
| `gpus[].board_part_number` | `null` when NVML can't say. The suffix after the board code varies between GPUs of one box (`692-2G520-0200-000` and `965-2G520-6300-0R1` side by side on one 8-GPU box), so only the board code (`G520`) is compared |
| `gpus[].nvlinks_up` | NVLink links up on that GPU (0 on a GPU without NVLink) |
| `gpus[].fabric` | NVSwitch fabric registration; `null` on a GPU with none |
| `nvswitch_count` | distinct NVSwitches the GPUs' links reach, by their PCI bus id. A cloud VM may hide switches behind the links; then the platform reads this as "not reported", never as proof |

**Matching it to the signed evidence.** The self-report is a cross-check, never the source of
truth: the GPU count and model come from the signed reports. Each NVML GPU is tied to exactly one
signed GPU report by its `pdi`; a GPU in one list and missing from the other is recorded, never
refused. Seen
on a confidential-computing GPU (driver 580.196.07):

| NVML field | Signed field | How they match |
|---|---|---|
| `gpus[].pdi` | serial number of the GPU's device-identity certificate ("GH100 A01 GSP BROM") in its signed certificate chain | the certificate serial is `41` followed by the PDI (`417B834255D9F59F77` ↔ `7B834255D9F59F77`) |
| `driver` | opaque field DRIVER_VERSION (3) | equal text |
| `gpus[].vbios` | opaque field VBIOS_VERSION (6) | bytes 3, 2, 1, 0, 4 as two hex digits each, dot-separated (`00db009602…` ↔ `96.00.DB.00.02`) |
| `gpus[].board_part_number` | opaque fields PROJECT (17), PROJECT_SKU (18) | the board code only (`G520`) |
| `cc.feature`, `cc.environment` | the signed report's CC claims | `on` / `production` on a CC box |
| `uuid`, `serial`, `module_id`, `pci_bus_id` | none | shown to people, never matched |

`nvswitch_count` is information only: it reads 1 on VMs that hide
their switches. Switches are proven only by signed switch evidence.

Unknown enum values come as `unknown_<n>`. Integers, text, booleans and `null` only. When NVML
can't be read the object is `{"v": 1, "source": "nvml", "read_ms", "error"}` with `error` one of
`nvml_unavailable` (no libnvidia-ml), `nvml_failed` (a required call failed), `nvml_timeout`
(over 10 s) or `nvml_busy` (an earlier read is still stuck), and the box logs
`gpu_setup_unavailable`. Neither the box nor the platform refuses a proof because of it.

**`status.detail`**: an object, `{}` when there is nothing to add. Keys the box uses:
`gpu_health` (list of `{index, xid_errors, ecc_errors, throttle_reasons: [str], temp_c?,
power_w?, mem_used_mib?}`, integers only) and, while weights load, `bytes_done`,
`bytes_total`. It never holds prompts, keys or other content.

**`done.receipt`**: the signed receipt, see [Receipts](#receipts).

**`order.args`**: per action, see [Order actions](#order-actions).

**`request.payload`** gains one key, `trishool`, see [Request payload](#request-payload).

## Joining

```
box                                   platform
 │ hello (signed by session key)  ──▶  limits, signature, Miner Key, miner checks
 │                               ◀──  challenge (60 s)
 │ evidence (proof binding nonce
 │   and session key)            ──▶  hardware check
 │                               ◀──  admitted  or  refused + close
```

- `hello` must arrive within 5 s of connecting. The box collects its hardware inventory
  before it first dials, so this never waits on a tool.
- `evidence` must answer this challenge's `nonce` before `expires_at`.
- A box that reconnects with the same session key (no reboot) still gets a `challenge` and
  answers it with an `evidence` frame for that nonce, signed by its session key, carrying the
  full evidence object. While the server's newest passed proof is fresh (two recheck
  intervals, 20 minutes) the platform checks only the nonce and the signature; once it is
  stale (a recheck that timed out, a long outage) the evidence is checked like a recheck,
  and a box that sends `{}` is refused (`proof_required`). The challenge also stops a
  captured `hello` being replayed. After a reboot the box has a new session key and gets the
  full check. Receipts keep naming the proof they named before the reconnect.
- Same box after a restart: a box with a new session key (a reboot, a VM stop/start, a
  preemption, or the agent restarting itself after 5 minutes offline) gets the full check, and
  when its proof names a machine its miner already has a server for (the same GPUs and CPU
  platform, or the same dstack VM) it is admitted as that server: `admitted.server_id` is the
  old id. The platform then sends `load_model` for the release that server had. The weights
  already on the encrypted data disk are checked, not fetched again, and an engine still
  serving that release (only the agent restarted) is taken over rather than restarted
  (`status.step` `engine_adopted`). Keys stay in memory only; nothing is kept across restarts.
- Then the box sends a `heartbeat` every `heartbeat_s` seconds (15), the first one at once.
  A heartbeat may also carry whole-box health (from 7 Dec; the hub accepts it before boxes send it): GPU read through NVML (`gpu_*`: use and memory, temperature, power, throttle flags 0/1, uncorrected ECC and XID counts; use is the mean, memory and power sums, temperature the max over the box's GPUs), engine (`engine_running`, `engine_preemptions` as a counter, `engine_gen_tps`) and machine (`box_cpu_pct`, `box_ram_used_mib`, `box_disk_free_gib`). All optional ints ≥ 0, never request or customer data; a box sends only what it could read.
  From 8 Dec (the hub accepts them before boxes send them): `gpu_xid_errors` counts the XID errors the box has seen since its agent started watching, and `gpu_xid_last` is the most recent XID code of the GPU with the most severe one (0 = none yet). Severity, worst first: the GPU or its memory is lost (for example 48, 64, 74, 79, 92, 95, 119, 120), a contained hardware fault (63, 94), anything else (usually the application, for example 13, 31, 43). The box reads XIDs from NVML XID events, else from `NVRM: Xid` lines in the kernel log, and leaves both fields out when it can read neither. Which source works goes once per line, in the first heartbeat after the box knows, as `gpu_xid_source` (`nvml`, `kmsg` or `none`); any other value is refused. `engine_started_at` is when the engine process last started and `box_booted_at` when the machine booted (unix seconds, from `/proc/stat` btime): fixed times rather than ticking counters, so the hub computes uptime. `frames_dropped` counts the platform frames the box refused on this line (a type it does not take there, a bad signature, or a `seq` not above the last one it accepted); it is sent only when above 0, so a platform numbering bug shows up at once (8 Dec: the first frame after `admitted` repeated `admitted`'s `seq` and was dropped).
  A `heartbeat_s` below 1 counts as 1.
- On a same-session reconnect the box still refuses a `challenge` that is expired, malformed
  or whose nonce it already answered.
- After `admitted` the box sends one `status` with its state, so the platform need not guess
  what a reconnected box is doing.

## Encrypted line†

`admitted` stays a text frame signed by the control key. It carries:

| Field | Rule |
|---|---|
| `server_id`, `heartbeat_s` | unchanged |
| `nonce` | the challenge nonce on this connection. Any other value closes the line |
| `enc` | `"aes-256-gcm"` or `"none"`. Absent means `"aes-256-gcm"` |
| `line_kex` | unpadded base64url of a 32-byte X25519 public key. Required when `enc` is `aes-256-gcm` |
| `compress_answers` | bool. Absent means true |
| `line_key` | required only when `enc` is `"none"` |

`enc: none` is accepted only when the box was built with the insecure-line flag. A release
refuses that flag. When the flag is false and `admitted` says `enc: none`, the box closes the
line. When the flag is true and `enc` is `none`, the line stays the signed JSON text frames
above, so a dev platform still works. `line_key` is not used on an encrypted line.

`hello` and the joining `evidence` stay outside encryption, signed with the session key.

### Key agreement

Only for `aes-256-gcm`. `shared = X25519(box kex private, admitted.line_kex)`. If `shared` is
32 zero bytes, the box closes the line. Both direction keys are HKDF-SHA256, length 32:

- salt = raw `line_kex` (32) ‖ raw box kex public (32)
- IKM = `shared`
- info `trishool-line-v1 hub-to-box` and `trishool-line-v1 box-to-hub`

The hub encrypts to the box with the first key. The box encrypts to the hub with the second.
The keys live in memory only. They are never logged, never written, and never put in `repr`.
The box forgets them when the line ends. A new admission derives new keys.

Fixed inputs (private key = SHA-256 of the seed text, X25519):

| | |
|---|---|
| box seed | `trishool box protocol v1 test box_kex` |
| hub seed | `trishool box protocol v1 test hub_kex` |
| hub → box | `abfc67f24e29219dcd3b22d4ad8b32abff3aa2be7e8666250d3d53c37a0945ec` |
| box → hub | `3d3beb036f13b10ce9438b3653ccfc86962a49c1a11fdd486a52a8187ce64522` |

### Binary frame

Both directions, every message after `admitted` on an encrypted line. The 12-byte header is
the AES-GCM nonce and is not sent again:

| Bytes | Contents |
|---|---|
| 0 | version `1` |
| 1 | flags. Bit 0 (`0x01`) means raw-deflate compressed. Every other bit is `0` |
| 2–3 | `0` |
| 4–11 | uint64 big-endian message number |
| 12… | AES-GCM ciphertext including the 16-byte tag (`AESGCM.encrypt` output) |

Message numbers start at 1, independently in each direction. The next number is exactly the
last plus 1. A failed tag, a bad header, a truncated frame, a skipped or replayed number, or a
message that does not decrypt with the key for that direction closes the line.

The plaintext is the same JSON envelope as a text frame. On an encrypted line the box does
not require a line-key signature. It still verifies the control-key signature on `order` and
`weights_key`. The hub still verifies the session-key signature on `evidence` and on the
receipt inside `done`. The box still signs every envelope it sends with the session key.

### Compression

A hub message whose flag bit 0 is set is raw deflate. The box inflates it with zlib `wbits=-15`,
in a worker thread so a large inflate does not pause heartbeats, and closes the line if the
output would grow past 64 MiB.

When `compress_answers` is true the box compresses only `chunk` messages (raw deflate, then
encrypt). It does not compress `done`, heartbeats, `status`, `evidence`, `cache_report`,
`failed`, `order_result`, or ssh messages. `done` carries the receipt signature and does not
share a compression with customer text. When `compress_answers` is false, chunks go uncompressed.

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
`challenge`. A permanent refusal is not redialled: close `4401`, or a `4403`/`refused` whose
reason says the key, miner or server is gone for good (`bad_key`, `unknown_key`, `key_revoked`,
`banned`, `unknown_miner`, `server_revoked`, `server_deleted`, `server_superseded`) or that the
box runs an image the platform does not accept (`wrong_compose`, `wrong_os_image`,
`wrong_key_provider`, `wrong_release`, `wrong_tee`, `debug_td`, `tcb_out_of_date`). The box
stops redialling at once and re-checks on its own instead: after 1, 2 and 5 minutes, then every
15 minutes, each wait from four fifths to all of that (`TRISHOOL_STANDDOWN_RECHECK_S` is the
first wait, 60 s, the next two are 2 and 5 times it; `TRISHOOL_STANDDOWN_RECHECK_CAP_S`, 900 s,
is every later one and a cap on all; at least 60 s each), in case the platform changed its mind
(a new allowed image, a settings change, a restored miner): a fix is picked up within minutes.
A re-check is a
normal join; there is no lighter "may I join?" call on the box line. The platform refuses key
and miner reasons at `hello`, before any `challenge`, so re-checking those costs it no proof
check; image and server reasons are only known from the proof, so those re-checks are a full
join, at most once per wait. A re-check that is admitted carries on as a normal line; one
refused for good again waits the next step. While stood down the line-down watchdog
neither restarts the agent nor uses the 4-hour safety net (a restart would only redial at
once); local faults still reboot. If a re-check ends any other way, the watchdog takes the
outage back, timed from then.

A Miner Key the miner rotated or revoked is refused `miner_key_rotated` or `miner_key_revoked`
(`refused` + `4403`). After a rotate, a box already on its line keeps serving on the old key,
and comes back on it after a line drop on the session it already proved (a platform restart
must not end it); the refusal comes at the first `hello` on a new session (the box restarted),
or once the miner revokes. A revoke is immediate:
the platform sends `refused` `miner_key_revoked` on every live line that joined on that key and
closes it, without a drain, so answers in flight end. Either way the key can never become valid
again and the box reads its key only at start, so the box does not re-check: it stops dialling,
logs one plain line saying the key was rotated (set the new key in `TRISHOOL_MINER_KEY` and
restart) or revoked, holds the watchdog and stays idle until someone restarts it. It does not
exit, since its container restarts on exit and would only redial.

Any other
refusal, including a code the box does not know, may clear (a proof check the platform can redo,
`report_data_mismatch` after it lost its state, a verifier that was down, `not_registered`), so
the box redials with a fresh `hello` and answers a fresh `challenge`, same keys and identity,
waiting 30 s doubling to at most 15 minutes (each from half to all of that) until admitted. The line-down watchdog restarts
the agent process after 5 minutes without a line, but never while a model or engine load is
running (it restarts once the load ends). A reboot is only for a confirmed local fault or the
4-hour safety net (the watchdog is the box's own, the platform never sees it). Confirmed means
3 bad GPU samples in a row (no GPUs seen, or an uncorrected ECC error), the event loop frozen
twice in an hour, or the agent crashing three times in an hour; never during a load. An engine
that exits (a new model or new settings that crash) is not a fault: the box reports `failed`
and waits for the next order. An engine that exits while serving is restarted by the box
itself, engine only, after 10 s, 60 s and 5 min; if none serves, the box stays `failed` for
the hub. Each nvidia-smi run is killed after 15 s. `load_model` of the
loaded release with different `engine_settings` restarts only the engine, in place (status
step `engine_settings`), unless they differ only in `served_model_name`, `admission` and the
effort settings: then the box switches the manifest it reads with no engine restart (see
[Served name update](#served-name-update)). A `429` with
`Retry-After` is a floor on the wait,
as above; any other close code (including `4409` and `4408`) is redialled with the normal wait.

## Answers: always streamed

Every normal answer travels as a stream, whatever the customer asked for. The platform turns the
stream into one whole answer for a customer who did not ask for `stream: true`. A sealed
request is the exception in [Sealed requests](#sealed-requests).

- `request.payload` is the customer's OpenAI chat request as JSON text. The box always runs
  it as a stream (`"stream": true`). It passes `stream_options` through as received and adds
  `"include_usage": true` when that key is missing, so a request that asks for
  `continuous_usage_stats` still gets a usage object on each event. The box forwards those
  usage objects unchanged.
- `chunk.data` is one or more whole events of the engine's OpenAI-compatible stream, each
  exactly `data: <chat.completion.chunk JSON>\n\n`, in order. An event is never split across
  two chunks. The engine's closing `data: [DONE]` is not sent: `done` ends the answer.
- **The first piece goes at once.** The box sends a `chunk` the moment its engine produces
  the first event, so time to first token is never delayed.
- **Then bundle.** After that, at most one `chunk` per answer every 50 ms, carrying every
  event produced since the last chunk. A customer still sees a smooth stream, and a box
  answering many requests at once sends about 20 frames a second per answer, not one per
  token. Whatever is left is sent in a last `chunk` before `done`.
- **Usage is on the last event** (the one with `usage` and no `choices`), as engines send it.
- `request` is served only while the box is `active` and not draining; otherwise the box
  answers `failed` with `overloaded`. A payload that is not a chat request with `trishool`
  and a `cache_salt`, or whose `trishool` object contains any other key, gets `failed` with
  `engine_error`.
- `done` carries `receipt` (and `aci_receipt` when the receipt context asks for it), never the
  usage: the usage is on the last event of the stream.
- Before the engine sees a request, the box runs its [admission](#admission) checks.
- `cancel` stops the answer: the box stops generating for that request and sends nothing
  more for it (a `failed` with `cancelled` is allowed).

### Admission

The box decides whether a request fits right now, plain and sealed alike, with one ordered table
of checks. Each refusal is `failed` with `overloaded`: an honest "no room now", never a fault.

| check | refuses when | mode |
|---|---|---|
| `state` | the box is not `active`, is draining, or runs a GPU proof | always enforced |
| `in_flight` | requests running ≥ the box's limit (128) | always enforced |
| `engine_queue` | the engine's waiting requests > `limit` | setting |
| `kv_fit` | uncached prompt tokens + answer reserve > free KV × (1 − `headroom_pct`/100) | setting |

- `kv_fit`: the box tokenizes the engine's messages (`/tokenize`) and counts the leading prompt
  tokens its cache index already holds (cache events; 0 when they are off). Free KV is capacity
  (`block_size` × `num_gpu_blocks`) × (1 − cache use), less what the admitted requests will
  still add: each one's uncached tokens until its first token, and its answer reserve less
  the tokens it has generated until it ends. With `protect_idle_pct` above 0, free KV is also
  less the idle cache (tokens the cache index holds beyond what is in use), at most that
  percentage of the capacity; 0 when cache events are off. The answer reserve is the
  request's `max_completion_tokens` or `max_tokens`, else `answer_reserve_default`, at most
  `answer_reserve_max`. A box with nothing else running or admitted never refuses on `kv_fit`.
- Engine numbers the box can't read never refuse.
- Modes: `off`, `shadow` (counted as "would refuse", the request is served) or `enforce`.
- Settings: the release's `engine_settings.admission`, all optional:
  `{"engine_queue": {"mode", "limit"}, "kv_fit": {"mode", "headroom_pct",
  "answer_reserve_default", "answer_reserve_max", "protect_idle_pct"}, "state": {"mode":
  "enforce"}, "in_flight": {"mode": "enforce"}, "retry_hint_ms", "detail"}`. Defaults:
  `engine_queue` shadow, limit 0; `kv_fit` shadow, 10, 4096, 16384, 0; `retry_hint_ms` 1000;
  `detail` false.
  Any other key or value is `engine_setting_not_allowed`. A change to `admission` (with or
  without a new `served_model_name`) applies with no engine restart.
- Detail: only when `detail` is true, a refusal adds `reason` (the check's name),
  `retry_hint_ms`, and, when `kv_fit` tokenized the prompt, `prompt_tokens` and
  `cached_tokens`. These fields appear only beside `overloaded`. A hub that does not accept
  them must not be sent them, so `detail` stays false until it does.
- Sealed requests: `state`, `in_flight` and `engine_queue` run before the blob is opened;
  `kv_fit` runs after. The capsule is marked used only when the request is admitted (see
  [Sealed requests](#sealed-requests)).
- Heartbeat: `admission` is `{check: {"would_refuse": int, "refused": int}}`, counts since the
  agent started, only checks with a count above 0, absent when none; `admission_ms` is the
  median time one admission took since the previous heartbeat (`/tokenize` included).
- Logs carry the check name and its numbers, never request or answer text.

### Answer time limit

A box that declared `time_limit` gets `time_limit_s` (an integer, 1 or more) on each `request`
and `e2e_request`: the seconds it has, from receiving the request, to end the answer. When that
time passes and the answer is still running, the box stops generating and ends the answer as it
does at any other cut: `done` with an `interrupted` receipt (`finish_reason` `null`) for what it
served. The platform counts that ending as its own time limit, never as the box's failure. A
request without `time_limit_s`, or a box that did not declare `time_limit`, keeps the box's own
limit of 600 seconds. The platform's limit for a streamed answer is a staff setting from 600 to
3600 seconds, so a box never gets more than 3600 (a box may refuse a larger value as
`invalid_request`).

### Resuming an answer

A customer may resume a cut answer: they send the answer so far as the last message (role
`assistant`) with `continue_final_message: true` in the chat body, and the model carries on from
there instead of starting again. Staff turn this on per model. A box that declared `resume` gets
`resume: true` on each `request` and `e2e_request` whose model has it on; only then does it pass
`continue_final_message` and `add_generation_prompt` from the chat body to its engine (checked as
booleans; with `continue_final_message` true the last message must be the assistant's and
`add_generation_prompt` must be false or absent, else `invalid_request`). Without `resume`, or
from a box that did not declare it, both fields are dropped as before. The platform checks the
same rules on a plain request before sending it; a sealed body only the box can check.

## Codes a box may send

- `failed.code`: `engine_error`, `context_too_long`, `invalid_input`, `invalid_request`,
  `overloaded`, `cancelled`, `interrupted`, `policy_refused`, `e2e_replay`, `e2e_model_mismatch`,
  `e2e_header_mismatch`, `e2e_open_failed`, `e2e_not_confidential`, `request_refused`
  (31 Dec 2026, [Request gate](#request-gate)). Any other value is treated
  as `box_error`. `policy_refused` stays a known name. The box does not send it. `invalid_input`
  is only a broken customer image. `invalid_request` is any other 4xx the engine gives the
  request before answering (not 404, 408 or 429): the engine refuses it the same way every time.
  The platform does not retry `invalid_input`, `invalid_request`, `context_too_long`,
  `e2e_replay`, `e2e_model_mismatch`, `e2e_header_mismatch`, `e2e_open_failed`,
  `e2e_not_confidential`, or `request_refused`, and it does not count them against the box. The
  box only sends the code (and, beside `request_refused`, the rule's name and numbers).
- `order_result.code`: `ok`, `busy`, `unknown_model`, `weights_hash_mismatch`,
  `engine_error`, `refused`, `timeout` (a `recheck` whose evidence took over 140 s),
  `internal_error` (the box's handler broke; it still answers).

## Limits after joining

A box says in `hello` how many answers it runs at once: `declared.max_in_flight`, an
integer from 1 to 256 (missing, not an integer, or below 1 counts as 8; above 256 counts
as 256). The platform allows about 200 frames a second per line plus 25 per answer it has
sent the box and not yet seen finish (at least 2 are counted, and never more than the box
declared; e.g. 64 answers open: 1,800 a second), plus 1,000 per sealed streamed answer open
(never more than the box declared): a sealed stream can't be bundled, so it sends a sealed piece
and a running-usage object per token. Chunks for a request the platform never
sent are dropped but still count. The platform may close a line that sends more
(`4429 too_many_frames`). A box that bundles as above never comes near it. It may also stop
an answer that grows too large, or that nobody is reading any more, by sending `cancel` for it.

`attest` is not a customer answer. `attest_result.error` is `bad_nonce`, `busy`, `timeout`,
`internal_error`, or a dstack code (`dstack_unavailable`, `dstack_bad_response`, …). It is not a
`failed.code`.

**Every message the platform waits on is answered.** If the box's handler for an `order`,
`attest`, `request` or `e2e_request` breaks, the box still sends `order_result` `ok: false`
`internal_error`, `attest_result` `{"error":"internal_error"}`, or `failed` `engine_error`.
Silence never stands for a failure.

## GPU proof

The box proves its GPUs the way Phala's ACI does: the check's nonce is bound in the TDX quote
only, and the GPUs are proven by what dstack's measured boot recorded.

- At boot, dstack's measured OS runs NVIDIA's `nvattest attest --verifier local` with its own
  random nonce, refuses to boot if any GPU fails its GPU policy (CC on, no DevTools, debug
  disabled, secure boot), saves the output, and extends RTMR3 with a `gpu-attestation` event:
  `{"version","provider":"nvidia","devices","cc_mode":"on","devtools","dbgstat","secboot","evidence_sha256"}`.
- Each proof (joining, `recheck`, `load_model`, customer `attest`) asks `Attest` for
  `include_boottime_gpu_evidence` and sends dstack's record unchanged in `boot_gpu_evidence`.
- The platform checks: the quote and its event log (RTMR3 replay) as for any proof; the
  `gpu-attestation` event's `evidence_sha256` equals SHA-256 of the record's bytes (hex-decoded
  `evidence`); the event's flags; and one passing claim per GPU in the record.
- No joining, `recheck` or `load_model` proof calls `AttestGpu`: it stalled under load on 7 Dec
  (cause never found), and dstack documents that its evidence is not bound to the TD. dstack
  runs one GPU collection at a time; that lock covers `AttestGpu` only, never `Attest`. Two
  exceptions: a box on Protected PCIe, which has no boot record to send (see
  [PPCIe proof](#ppcie-proof)), and a customer `attest` that asks for it (see
  [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)).

What this proves, and what it does not: these GPUs passed NVIDIA's check, under a GPU policy
that is measured too, when this VM booted, and the VM is the one quoting now. It is not a fresh
GPU signature over the check's nonce. A GPU fault later is a health matter
(`status.detail.gpus`), not a proof.

## PPCIe proof

A box picks its GPU proof itself, from what it measures; a compose never says which (decided
14 Dec 2026: one compose per release, identical on every machine). `TRISHOOL_DECLARED_PROFILE`,
`TRISHOOL_EXPECT_GPUS`, `TRISHOOL_GPU_PROOF`, `TRISHOOL_GPU_COUNT` and `TRISHOOL_NVSWITCH_COUNT`
are never read: an old compose that still sets them starts, logs `hardware_env_ignored` with
the values, and the measured hardware wins.

| Measured | Proof |
|---|---|
| No GPU device nodes (`/dev/nvidiactl`, `/dev/nvidiaN`) and nvidia-smi lists none | none (`gpus: []`, no boot record, empty inventory) |
| GPU device nodes but nvidia-smi lists none | refused (`no_gpus`), asked again at the next challenge |
| 1 GPU, dstack sent a boot record, no NVSwitch nodes | the boot record (above) |
| anything else with GPUs (several GPUs, or no boot record because the GPU check was off) | fresh evidence: this section, N = the GPUs nvidia-smi lists, M = the `/dev/nvidia-nvswitchN` nodes the box was given |

The plan is measured on the first proof of a boot and kept (GPUs are fixed for a VM's life); the
box logs it as `hardware_detected` (GPU count and model, NVSwitches, proof, boot record yes/no).
A fresh-evidence box whose dstack also wrote a boot record (dstack's default GPU policy) sends
that record too, so a platform that checks it on the single-GPU path can still use it on a
plain recheck. The box never refuses itself on a count: the platform holds the evidence to the
layout of the shape NVIDIA proves. An 8-GPU box with 4 NVSwitches in Protected PCIe mode
(its GPUs report CC off) boots with exactly `{"attest_gpu": false}` as its
`requirements.gpu_policy` (nothing else in it).

When it collects (dstack's `AttestGpu` stalls when the GPUs are busy):

```
boot → agent starts, engine not started (GPUs idle)
     → dial, hello, challenge → full GPU + NVSwitch evidence for the challenge   ← join
     → admitted → load_model (TDX side only) → weights key → engine starts → active
recheck order                      → TDX side only, fresh nonce
recheck order with full_gpu: true  → full GPU + NVSwitch evidence, at a quiet moment
```

- **Join** (every `challenge`, first join and reconnect): full evidence. On a fresh boot this
  comes before any engine start, because orders (and so `load_model`) are acted on only after
  `admitted`.
- **`recheck`**: the TDX side only, unless its args carry `full_gpu: true`. The GPUs are passed
  to the TD at launch and cannot change while the TD lives, so a fresh quote from the same TD
  speaks for the same GPUs; the platform decides when it wants fresh GPU evidence again.
- **`load_model` and `grant_challenge`**: the TDX side only (the join proved this TD's GPUs).
- **`switch_evidence`** (opt-in, see [NVSwitch reports: required or learn](#nvswitch-reports-required-or-learn)): a box that understands it declares
  `hello.declared.switch_evidence: 1`. Only to such a box, and then always, the platform sends
  `switch_evidence: "required" | "learn"` on `challenge`, in `recheck` args, in `load_model`
  args and on the customer `attest`. Absent means `required`; any other value is `bad_field` (an
  order: `refused`). A box that did not declare it never gets the field (it refuses unknown
  fields).
  - **`required`**: as before; a failed NVSwitch collection refuses the proof.
  - **`learn`**: the box still tries to collect NVSwitch evidence, best effort, inside its own
    20 s limit. Any failure (nvattest error, timeout, bad output, wrong count, crash) is reported
    and never blocks the join or recheck; `gpus` then holds the GPU bundle only, and the box does
    not try again for the rest of that boot. A full proof in learn mode carries
    `switch_learning: {"tried": bool, "collected": int, "error"?: str, "stopped": bool,
    "took_ms": int}`; `stopped: true` means not tried this time because a try failed earlier
    this boot. It is learning data, never a reason to refuse.
  - GPU evidence is collected as before in both modes. `load_model` and `attest` accept the
    field with no effect: neither collects GPU evidence.
  - The GPU setup self-report (`gpu_setup`, below) is learning data of the same kind: best
    effort, never blocking; its `nvswitch_count` is information only.
  Vectors: `box_state.switch_evidence_rule`, `box_state.switch_learning`.
- **Quiet moment**: the box collects full evidence only when no answer is in flight, and turns
  new answers away (`failed`, `overloaded`) while it collects. It waits up to 20 s for one and
  never refuses work to make one. A `recheck` with `full_gpu: true` that finds none answers
  `busy` and sends no `evidence` (the platform asks again later, or drains the box first); a
  join that finds none ends the connection and redials.
- A TDX-only proof sends `gpus: []`. A full proof's `gpus` holds the GPU bundle, then the
  NVSwitch bundle when M > 0 (`boot_gpu_evidence` only when dstack wrote one, see above):
  - `{index: 0, evidence: {vendor: "nvidia", format: "nvidia-nvattest-collect-evidence-json-v1",
    evidence_json: [...]}}`: the evidence list of dstack's `AttestGpu`, called with the GPU nonce
    (see [Evidence binding](#evidence-binding)), exactly N entries, one per GPU;
  - `{index: 1, evidence: {vendor: "nvidia", format:
    "nvidia-nvattest-collect-evidence-nvswitch-json-v1", evidence_json: [...]}}`: the `evidences`
    of `nvattest collect-evidence --device nvswitch --nonce <GPU nonce hex> --format json`,
    exactly M entries, one per NVSwitch. Absent when M = 0 (nvattest never runs).
- Each entry is nvattest's own `{arch, certificate, evidence, nonce}`, unchanged: `evidence` is
  the device's signed SPDM GET_MEASUREMENTS exchange (base64).
- The platform admits such a box only on a host profile made for it, whose GPU policy event
  must be SHA-256 of `{"attest_gpu":false}` with no `gpu-attestation` event. It checks, from the
  devices' signed reports and against the box type's GPU layout (its own data, never the box's
  counts): N GPUs and M NVSwitches, every report over the GPU nonce, every GPU's signed mode,
  every NVSwitch locked, M distinct NVSwitches that each see the same N GPUs, and every GPU
  seeing exactly those M NVSwitches (the rules of NVIDIA's PPCIe verifier and dstack PR #1643).
  NVIDIA NRAS then checks every GPU and every NVSwitch.
- NVSwitch evidence needs the dstack OS's own `/usr` read-only at `/run/dstack-os/usr` (its
  `nvattest`, `libnvat` and `libnvidia-nscq`, run under the OS's own loader; none of them is in
  the image) and the NVSwitch device nodes. The one release compose grants neither (a device
  list depends on the machine), so today a box sends GPU evidence only (M = 0); a box type whose
  layout needs NVSwitch reports and has no waiver is refused by the platform.
- A box that cannot collect does not prove, and sends no `evidence`: `attest_gpu_unavailable`,
  `nvattest_unavailable`, `ppcie_gpu_evidence_bad`, `ppcie_switch_evidence_bad` (includes no
  switch evidence at all), `ppcie_gpu_count_mismatch`, `ppcie_switch_count_mismatch` (not
  exactly N or M reports), `ppcie_collect_timeout` (AttestGpu and nvattest together past 30 s).

What this proves, and what it does not: these GPUs and NVSwitches are genuine, signed a fresh
nonce bound to this TD's quote, and run as one locked PPCIe fabric at that moment. GPU-to-GPU
NVLink traffic in PPCIe is not encrypted (NVIDIA's design), and nothing binds a device to this TD
in hardware. `tests/vectors/ppcie_evidence_v1.json` holds the two inputs and the `gpus` list for
N = 8, M = 4.

## Customer attestation†

The hub asks the box to prove itself to one customer. The box writes the card. The caller does
not. The hub copies these bytes. It does not rebuild them.

`attest` carries `nonce`: exactly 64 lowercase hex characters, and not 64 zeroes. Anything else
is `attest_result` `{"error":"bad_nonce"}` and dstack is not called. The box runs one proof at
a time, on its own task, and up to four more wait. A fifth while four are waiting is
`attest_result` `{"error":"busy"}` and dstack is not called. Heartbeats are not held behind a
proof. Each `attest` is answered within 12 s of arriving, waiting included (under the customer
path's 15 s cap, so the platform gets the box's answer or error rather than silence): one that runs
out of time is `{"error":"timeout"}`. One waiting more than 4 s for the proof ahead of it is
`{"error":"busy"}`. A proof that times out marks dstack as stalled for 30 s: every `attest` still
waiting, and every new one in that time, is answered `timeout` at once without calling dstack.

Every `attest_result` (a proof or an error) echoes the attest's `nonce`, so the hub matches each
answer to its request exactly rather than by order (8 Dec). Only a nonce of exactly 64 lowercase
hex characters is echoed (64 zeroes included); the answer to any other is `{"error":"bad_nonce"}`
without `nonce`. An `attest_result` whose `nonce` is anything else is refused. A hub must accept
`nonce` before boxes send it.

The card is sorted compact UTF-8 JSON, the same encoding as a signed envelope. For this object
that is JSON Canonicalization Scheme. No floats.

`subject` always has `replica` (the admitted `server_id`) and `release` (`box_release_id`). It
also has `model_release_id` and `manifest_hash` when a model is loaded and every weight file has
passed its check. While the box is loading, or when no model is loaded, those two keys are
absent. A [binding 2](#evidence-binding) box also puts `engine` (`{release_id, digest}`, as in
`evidence.engine`) in `subject`, as the launcher last read it; the card, and so its digest, changes
when the engine does. It is proof data for machines only; nothing shows it as a label.

| Field | Rule |
|---|---|
| `subject` | the object above |
| `not_after` | int, unix milliseconds, now plus 24 hours |
| `e2e_key` | the current ML-KEM-768 public key, unpadded base64url |
| `receipt_key` | the boot Ed25519 public key, unpadded base64url |
| `tls_public_keys` | `[]` |

`keyset_digest` is `sha256:` and the hex SHA-256 of the card bytes. The statement is the same
JSON encoding:

```json
{"keyset_digest":"<keyset_digest>","nonce":"<64 lowercase hex>","purpose":"aci.report_data.v1"}
```

`report_data` is SHA-256 of the statement bytes followed by 32 zero bytes (64 bytes). The GPU
nonce is SHA-256 of the statement bytes (32 bytes). dstack `Attest` is sent
`{"report_data":"<hex>","include_boottime_gpu_evidence":true}` for this proof and for the joining
proof. `Info` is the existing info call. Unless the attest asks for fresh GPU evidence (below),
the box does not call `AttestGpu`: `gpu` is `""`, and the GPU proof is the boot record inside
the `attestation` body (`boottime_gpu_evidence`).

`attest_result` returns the three HTTP bodies unchanged, the exact UTF-8 response strings:

`{"attestation":"<raw body>","info":"<raw body>","gpu":"","keyset_digest":"sha256:…","card":"<card bytes>"}`

`card` is the card's exact canonical JSON as a string; `keyset_digest` is `sha256:` plus the
SHA-256 of its UTF-8 bytes. A customer checks the digest, then reads `e2e_key` and
`receipt_key` from the card.

The locked vector is `aci` in `tests/vectors/box_protocol_v1.json`. The hub copies `card`,
`statement`, `report_data` and `gpu_nonce` from that object.

Fixed inputs: nonce `0123456789abcdef` repeated four times, `not_after` `1800086400000`, replica
`01960000-0000-7000-8000-000000000001`, release `r42`, model `rel-1`, manifest
`cd` repeated 32 times. The end-to-end public key is ML-KEM-768 from SHA-512 of
`trishool box protocol v1 test e2e`. The receipt public key is Ed25519 from SHA-256 of
`trishool box protocol v1 test receipt`. These are test keys only.

Statement the hub copies:

```json
{"keyset_digest":"sha256:d6fa041893609814c51f3922e50819da8bee922c527bfa248c7abe3ec717e833","nonce":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","purpose":"aci.report_data.v1"}
```

`report_data` the hub copies:

`b843d8602d58d97644f4f5747a41ee1a6ad1bbecf680da3ab08b7fc6db162aae0000000000000000000000000000000000000000000000000000000000000000`

GPU nonce the hub copies:

`b843d8602d58d97644f4f5747a41ee1a6ad1bbecf680da3ab08b7fc6db162aae`

Card the hub copies:

```json
{"e2e_key":"TdoD5hLPfRNhYkzEG2BBILkj6-Bi-VwBpfUlqCNbR8Ynztqsr1fLmME5kQSjUkF-xDFyHYbGnvgYgYQXaWiqYbUwkuIe99JHX7a4lcgGFEHFJsR4FwpisJK5tRc63zyzotdjrIk6NBNr2jQ2aBYmProUxOhz_MrLLlAvwfAAkse8hkY6nRklJUTC84V3lRgQT2tKqxGVz_kxaSQ5xyYF3lu5POQlQZUF7DPOuwuFtqHI1_YF3PiK_fcNI_snOWEuLogRobLM2sFn5rAT4KZs9xQwnSOSygwe4CyjblIDPgUEUrwdsBQK4yJav0IKFWKUfFZOzPZUBwoecAGBWLbIFfZdZNNAIgGSs2EwfhiJ3Qtx2Xi_R7ByA6xcBMdbCxBhQ-dZbccYB4TDNOOh-hK5CEh4ELs_aJQZ7fyqrOfOUeBEMuJks9y3CMa3lcOuPoN-rjayREA4_cmfQQqTu-Zp6QOg7BpaTlIswIJjSpC4BChf30ETpfouEkQMX1k_cWg3kuhIvYov6rY-7MGDHUab4HaWs8YKL7shHhs6ULGDFbd1ZhYJEDZGXBqZ2wPKUjsDg6kG23d-4UG_ropgEonHSwiME5oWUlq2joOqPBeIIIc7ZkVBazK6EwmNOys5Z6AqDcqWkKMoWGQmV9Vudrefhel_4xvCcNGbRokASBV0loAnGihKYaOigztRnjuxlqS2L1UUk8JrAygmHEJrjcNHX0MF0_SIlCGoMMRuYaHEKVISqyQthNYz8MYHAKu9-Rpn9NlirlcO4Wmm_5OedReHL4wWrkwnIAe75PVcapNWZtFecSkJbbsimBmnpXp_rxiIwOwfEuVQMculq2ORE9FxWjsmrVdqU8qocPYiR-YYHXjKHXGzgQUWuedIMBMlJBRu3QwrfZW2UhpWHfGDg-KSJgu4WxgdhZeTRMdMAoKqAQtl0jdfmHyJvSJwftghdGVhqwFIoxsQOHIUgLw_h5MGKjtrLFCp4HRoguYmDZSKe6YqNWaDuInFDBFk08J2bmSm6zwXF7mmXlouC9i35IDB4Sd8S2Y5tfl5daFFjZrJTDp5x4aSivKC5YchhCdTM8m0KEpx_UsFsnmrPYdae_FsU6PMKPd0oBiGnRNFE2FKU5dZYwBtisAoS6uSuZRqa7E7a2jIjLY6oYSHvshVp6wpxLrAAtpkNFh-YipF9LRJ5hRrx6U6jVwbd2jG8nkYYsAt6POYSQgyghZxvslLcwtnfggo8ccPEIYvWHFZYwECkofDkQljsMK3iDCjr9NtBYk8IHgLMDKnvGQj_nWGFdqF_rOARKeYN5UQApmLmQpcaHC5hoxA-4J3svMFL1sXtcpBJ1OULOEBylo0g9lrm-S4mMAUCfcqApAT_-hjD0yEkZVyg2izSjW4WZuBxZgswdSXOep3gXcKf7wkbSilhNoWfZCRyVGs3dlL_KSKrsc__CxdR2S6eTph0NFsFAaRsXGrCLZBqguxg8NEiYs8Nxpu1IW-kok-x3kwkQgavOHD1wQu9JSAi1teVObL7FDNiDDOUdWr5lSlEaBcpVXq4jKETbKXBnWQWlQymv2EUhUf5II","not_after":1800086400000,"receipt_key":"qnTnk-CzPvU0m6mDfdLAzhTf4sIrqaGwwCgxaydER0k","subject":{"manifest_hash":"cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd","model_release_id":"rel-1","release":"r42","replica":"01960000-0000-7000-8000-000000000001"},"tls_public_keys":[]}
```


After a rotation the box sends `keys` with the new `e2e_key` and `not_after` exactly 24 hours
ahead. The receipt key does not change. The previous end-to-end private key still opens a
request sealed to it until one hour after the rotation.

### Fresh GPU evidence on request

A customer may ask for NVIDIA evidence signed over its own nonce: Phala ACI's
`nvidia.attest_gpu`, asked for at the platform with `gpu=fresh`. It is opt-in and the platform
rate-limits it. The boot record above stays the GPU proof of every other attest.

- **Only to a box that says it understands it.** A box declares `hello.declared.customer_gpu: 1`.
  Only to such a box, and only when the customer asked, the platform adds
  `gpu_evidence: "fresh"` to `attest`. A box that declared nothing never gets the field (it
  refuses unknown fields). `"fresh"` is the only value; anything else is `bad_field`.
- **Order.** The box first proves exactly as above (`Attest` with the same `report_data`, then
  `Info`). Then it calls dstack `AttestGpu` with `{"nonce": "<hex of the GPU nonce>"}`. The GPU
  nonce is SHA-256 of the statement bytes (the `aci` vector's `gpu_nonce`), the value the
  platform reports as `nvidia.nonce`. `gpu` is AttestGpu's HTTP body unchanged, the exact UTF-8
  string; NVIDIA's signed `eat_nonce` in it equals the GPU nonce. The customer quote's
  `report_data` is unchanged.
- **One GPU collection at a time on the box**, across customer attests and [PPCIe](#ppcie-proof)
  `full_gpu` rechecks. No quiet moment is waited for: a customer must not be able to pause
  serving. (AttestGpu on a serving single-GPU box took about 50 ms, 286 ms at worst, and did not
  slow serving.)
- **Budgets.** AttestGpu gets at most 5 s. An attest that carries `gpu_evidence` is answered
  within 17 s of arriving (the 12 s above plus 5 s), waiting included; the queue rules above are
  unchanged.
- **When the box cannot**, the quote is still returned, with `gpu` `""` and `gpu_error` saying
  why:

| Situation | `gpu` | `gpu_error` |
|---|---|---|
| AttestGpu answered 200 within 5 s | its body | absent |
| A GPU collection is running (a recheck's), or the box is in the back-off below | `""` | `gpu_busy`, at once; AttestGpu is not called |
| AttestGpu took more than 5 s: the box hangs up | `""` | `gpu_busy` |
| The box expects no GPUs, dstack has no AttestGpu, or AttestGpu answered an error | `""` | `gpu_unavailable` |

- **Back-off.** After the box hangs up on an AttestGpu (over its 5 s, or the attest ran out of
  time while it ran), it calls AttestGpu for no one for 300 s, dstack's own limit for one
  collection: hanging up may not stop dstack's run. In that time an attest with `gpu_evidence`
  gets `gpu_busy` at once, and a `full_gpu` recheck answers `busy`.
- **A `full_gpu` recheck that meets a running customer collection** answers `busy` too. The
  platform retries `busy` and never fails a box for it.
- `gpu_error` comes only with a proof whose `gpu` is `""`, and only to an attest that carried
  `gpu_evidence`: never with `error`, never with a non-empty `gpu`. Its codes are `gpu_busy` and
  `gpu_unavailable`. An operator-attested box does not declare `customer_gpu`.
- **What it proves, and what it does not.** These GPUs signed the customer's nonce just now.
  dstack documents that AttestGpu does not by itself bind the GPU to this TD, so the customer
  also checks that the fresh evidence's GPU identities (UEIDs) are the ones in the boot record
  that RTMR3 measures.
- Vectors: `contract_attest_gpu_fresh`, `contract_attest_gpu_fresh_switch_learn`,
  `contract_attest_result_fresh_gpu`, `contract_attest_result_gpu_busy`,
  `contract_attest_result_gpu_unavailable`, and the `contract_attest_gpu_evidence_*` and
  `contract_attest_result_gpu_error_*` refusals.

## Operator-attested boxes

A box run by the network operator on hardware without a TEE runs the same image with
`TRISHOOL_TEE_MODE=operator`: "operator-attested (proved by operator)". It never opens the
dstack socket. Heartbeats, weights, the engine and TOPLOC are the same code as on a TEE box;
only the proof and the receipt's `served` block differ. Such a box proves who it is and what it
runs, not that its host cannot look inside: the operator vouches for it, and customers who ask
for TEE boxes only never reach it.

**Box key.** Ed25519, made on first start and kept on the data disk at
`<TRISHOOL_DATA_DIR>/operator-attest/box_key` (the raw 32-byte seed, file `0600`, folder `0700`),
and used again on every boot. A key file that is unreadable, not 32 bytes, a symlink or
readable by group or others stops the agent at start: it never makes a new key over a bad one.
The key is never logged or sent; only its public key travels. `dstack` and `fake` boxes have none.

**Evidence** (joining, `recheck`, `load_model`), same challenge and nonce rules as a TEE box:

```json
{"format": "trishool-operator-attested-v1", "report_data": "<hex>", "model_release_id": null,
 "operator_attestation": {<statement>, "sig": "<box key signature>"},
 "gpu_inventory": [...], "weight_hashes": {...}, "served_model": null}
```

`report_data` is the [Evidence binding](#evidence-binding) digest. The statement holds every key
below, `null` where a value is not available, and `sig` is the box key's signature over its
canonical bytes (the statement without `sig`, keys sorted, no spaces, no floats):

| key | value |
|---|---|
| `purpose` | `"trishool.operator.evidence.v1"` |
| `box_key` | the box key, unpadded base64url |
| `session_key` | this boot's session key |
| `report_data` | the same hex as the outer `report_data` |
| `images` | `{"agent", "engine"}`: `sha256:<64 hex>` from `TRISHOOL_AGENT_IMAGE_DIGEST` and `TRISHOOL_ENGINE_IMAGE_DIGEST` |
| `gpus` | `[{"name", "uuid", "memory_mib", "driver"}]` from NVML, in index order |
| `gpu_evidence` | `null`, or `{"vendor": "nvidia", "format": "nvidia-nvattest-collect-evidence-json-v1", "nonce": <hex gpu_nonce(report_data)>, "evidence_json": [...]}` when `nvattest collect-evidence` gives evidence |
| `cpu` | `{"model": str, "cores": int}` (physical cores) |
| `memory_bytes` | total RAM |
| `disk` | `{"total_bytes", "free_bytes"}` of the data disk |
| `tpm` | `null` (reserved for a TPM quote over `report_data`) |
| `gpu_report`? | the GPU self-report (below), `null` when NVML can't be read or the box has no GPUs. Absent from boxes built before it |
| `gpu_setup`? | the [GPU setup](#gpu-setup) report without each GPU's `serial` and `pdi` (the statement is published whole), `null` when the box has no GPUs. A failed read is sent as its reason (`{"v", "source", "read_ms", "error"}`). Sent only when `TRISHOOL_OPERATOR_GPU_SETUP=1` (default off): a platform that doesn't accept it refuses the whole statement |

**GPU self-report (`gpu_report`, v1).** What NVML itself answers, read on every proof (join and
recheck), never parsed from `nvidia-smi` text:
`{"v": 1, "source": "nvml", "nonce": <the challenge nonce, as sent>, "driver": "580.196.07",
"cuda": "13.0", "cc": {"environment", "feature", "devtools"} | null, "gpus": [{"index", "name",
"uuid", "memory_mib", "vbios", "pci_bus_id", "pci_device_id": "0x…", "pci_subsystem_id": "0x…"}]}`.
Integers and text only. `cc` is `null` when the driver has no confidential-computing query;
`cuda` is `""` when NVML can't give the CUDA driver version (read from the kernel driver, not
libcuda, which the agent image doesn't carry). It is
signed by the box key with the rest of the statement and bound to the challenge by `report_data`;
it is **not hardware-signed** (a GPU with confidential computing off signs nothing), so the platform
checks it against the box's other facts and its box type and labels it "self-reported by box,
checked by platform". A read that fails or takes over 20 s gives `null` and one log line
`gpu_report_unavailable` (`nvml_failed`, `nvml_timeout`, `nvml_busy`), never a refusal. The agent sends
the key only when `TRISHOOL_GPU_REPORT=1` (default off): a platform that doesn't accept it refuses
the whole statement.

The box does not prove when an image digest is missing or not `sha256:<64 hex>`
(`image_digest_missing`), or when it expects GPUs and NVML lists none (`no_gpus`). No GPU
evidence is not a refusal: a GPU with confidential computing off has no report to sign, and the
box logs one line with the reason (`nvattest_missing`, `nvattest_failed`, `nvattest_bad_output`,
`nvattest_no_evidence`). The weights event is never recorded (`emit_event_unavailable`).

**Customer attestation.** `attest_result` keeps its fields with `attestation`, `info` and `gpu`
all `""`, and adds `operator_attested`
`{"format": "trishool-operator-attested-v1", "box_key", "sig"}`: `sig` is the box key's signature
over the exact statement bytes a TEE box binds into its quote
(`{"keyset_digest", "nonce", "purpose": "aci.report_data.v1"}`). The caller checks the box key
against a card the operator signs for that box.

**Receipts.** An operator-attested box writes `served.tee = "none"` and
`served.trust = "operator_attested"` in receipt v2. A TEE box writes `hardware` and the
`served.tee` its own last proof carried (see [Receipt v2](#receipt-v2)).

**Compose.** `release.py render-operator --values <file> --out <dir>` writes a plain Docker
Compose file (template: `image/compose/docker-compose.operator.template.yml`): the same two
services and rules as the sealed compose, both images pinned by digest and their digests written
into `TRISHOOL_AGENT_IMAGE_DIGEST` / `TRISHOOL_ENGINE_IMAGE_DIGEST`, no dstack socket, the box
key on the data volume, and the Miner Key as a Docker secret file (`MINER_KEY_FILE` on the host,
read through `TRISHOOL_MINER_KEY_FILE`), never an environment value. Its lint refuses a dstack
socket, a missing or mismatched digest, a tag-only image and a Miner Key in the environment.
`CONFIDENTIAL=true` is refused when rendering an operator-attested box: a confidential agent
never declares training, and the operator compose always carries the training service.

Vectors: `tests/vectors/operator_attested_v1.json` (fixed test seeds) holds a statement, its
canonical bytes and signature, and a customer `operator_attested` signature.

## Orders

`action` is one of `drain`, `load_model`, `restart_engine`, `recheck`. The box obeys an
order only if all of these hold, and otherwise refuses it and does nothing:

1. signed by the control key;
2. `to` equals the box's own session public key;
3. within the clock allowance: `expires_at` is at most 30 000 ms in the past, or at most 90 000 ms in the future (the 60 s lifetime plus 30 s of drift either way). The platform still sets `expires_at` to now + 60 000. The same window applies to a challenge and to a `load_model` nonce;
4. its `order_id` has not been seen before.

A `recheck` carries `args.nonce`; the box answers with a fresh `evidence` for it.

An order that fails any check is answered with `order_result` `ok: false`, `code: refused`,
and the box does nothing. A frame that is not a well-formed, correctly signed `order` is
dropped without an answer, like any other bad frame.

### Order actions†

Each action has its own `args`, strict like every shape here. The box answers every accepted
order with `order_result` when the action is over, which for `load_model` can be minutes.
The box runs one `load_model` or `restart_engine` at a time; another one that arrives meanwhile
is answered `busy`.
A line drop does not stop a running `load_model` or `restart_engine`: it carries on while the
box redials. Its `order_result` belonged to the old connection and is not sent; the `status`
after the next `admitted` says where the box is (`starting` with the current `step`, or
`active`). If the agent itself stops mid-way, the box sends `status` with `error_code`
`load_interrupted`: `hardware_verified` when no model was loaded, else `failed`.

| Action | `args` | What the box does | `order_result.code` |
|---|---|---|---|
| `drain` | `reason: str` (default `""`), `deadline_s: int` (default 900, at most 900) | stops accepting answers, lets running ones finish until the deadline, then ends them (receipt outcome `interrupted`); sends `status` `draining` first | `ok` |
| `restart_engine` | `reason: str` | restarts its engine; `status` `starting`, then back to its earlier state, or `failed` | `ok`, `busy`, `engine_error` |
| `recheck` | `nonce: str`, `full_gpu?: bool`† (default false), `switch_evidence?: "required" \| "learn"` (only to a box that declared `switch_evidence`) | sends `evidence` for `nonce` (bound to the loaded release, or none), then the result. `full_gpu` matters only to a [PPCIe](#ppcie-proof) box: fresh GPU + NVSwitch evidence at a quiet moment instead of the TDX side only | `ok`, `refused` if the nonce is expired, malformed or already answered, `timeout` if the evidence took over 140 s, or `busy` if `full_gpu` found no quiet moment in 20 s, or met a customer's fresh GPU collection or its back-off (see [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)) (no `evidence` is sent for either) |
| `load_model` | `model_release_id: str`, `manifest: object`, `manifest_sig: str`, `nonce: str`, `weights?: object`†, `weights_release_id?: str`†, `disk?: str`†, `protect?: str[]`†, `switch_evidence?: "required" \| "learn"` (only to a box that declared `switch_evidence`), `served_aliases?: str[]` (only to a box that declared `served_aliases`), `aliases_until?: int` (only to a box that declared `served_name_update`) | see below | `ok`, `busy`, `refused`, `unknown_model`, `weights_hash_mismatch`, `engine_error` |
| `served_name_update`† | `model_release_id: str`, `manifest: object`, `manifest_sig: str`, `served_aliases?: str[]` (0 to 4, default `[]`), `aliases_until?: int` (only to a box that declared `served_name_update`) | gives the serving release a new public name, with no engine restart and no drain. See [Served name update](#served-name-update) | `ok`, `busy`, `refused`, `not_serving`, `name_update_mismatch` |
| `launcher_order`† | `order: str` (1 to 8192 characters: a launcher order an admin signed) | hands the order's bytes to its launcher unchanged and answers with what the launcher said. See [Launcher order relay](#launcher-order-relay-box_statelauncher_order) | `ok`, `launcher_unavailable`, `launcher_error`, `launcher_<code>` |

`load_model` in order: check that `manifest.model_release_id` equals `model_release_id` and that
`manifest_sig` is the control key's signature over the [manifest](#manifest) (else `refused`);
send `evidence` for `nonce` bound to that release; unless the same release is already serving,
wait up to 120 s for the `weights_key` for it (else `unknown_model`); download the ciphertext,
check and decrypt it (`weights_hash_mismatch` if a hash differs); start the engine and wait for
it to be ready (`engine_error` if it fails); then `status` `active` and the result `ok`. The
`order.expires_at` is also the last moment the box accepts `nonce`. Anything that fails leaves
the box not serving (fail closed), with a `status` whose `error_code` says why. A `keep` load
leaves the old engine running while it downloads; if it fails, a later `load_model` for that old
release (the platform's roll back) counts as "already serving": proof, then `active` at once.

A `load_model` of the release already serving whose manifest differs from the loaded one only
in `engine_settings.served_model_name` does not restart the engine on a box that declared
`served_name_update`: proof, then the [served name update](#served-name-update), then `active`
at once. A load whose other settings differ still restarts the engine.

A `weights_key` nobody is waiting for is ignored.

### Served name update†

A model rename reaches a serving box with no engine restart. Only a box that declared
`served_name_update` gets the order. The box checks, in order, and each failure changes nothing:

1. `manifest.model_release_id` equals `model_release_id` and `manifest_sig` is the control
   key's signature over the manifest, else `refused`;
2. no `load_model` or `restart_engine` is running, else `busy`;
3. the box is `active` and serves exactly that release, else `not_serving`;
4. the manifest equals the loaded one except `engine_settings.served_model_name`,
   `engine_settings.admission` and the effort settings (`reasoning_effort_map`,
   `reasoning_effort_default`, `can_disable_thinking`), else `name_update_mismatch` (30 Dec 2026:
   an approved release's admission change reaches its boxes this way, with no drain; see
   [Admission](#admission); 1 Jan 2027: its effort settings too, read per request by the box and
   never by the engine; see **Reasoning effort** under Requests).

Then it switches its name layer. The public name is the new `served_model_name` (the release
id when absent). The engine keeps the name it started with and is still asked under it.

- A sealed body is accepted under the public name, or under one of `served_aliases` before
  `aliases_until` (unix ms; absent: until the next order or load replaces them). Any other name
  is `e2e_model_mismatch`.
- Every answer frame's `model` is the public name: plain and sealed, streamed and whole. The
  receipt's `model` is the public name too.
- The loaded manifest is the new one. The card subject's `manifest_hash` and the heartbeat
  `settings_digest` follow at once. The box sends a new end-to-end key (`keys`), so the
  platform rechecks it and the next proof carries the new card. Where dstack takes it, the box
  extends RTMR3 with a `trishool.model-weights` event for the new hash.
- Receipts' `weights_manifest_hash` keeps the old hash until receipts name a check whose
  evidence was collected after the update, so a receipt never names a check that measured
  another hash.

The answer is `ok`. The same order again is `ok`, with its aliases replaced. A load of another
release, or an engine restart with other settings, ends the name layer. So does an agent
restart; the platform sends the order again.

### Signed ciphertext links†

When the platform's storage is private, `weights_key` also carries `urls`: one short-lived signed
link (GET, about 60 minutes) per manifest file, to that file's `.wenc` ciphertext, and
`urls_expires_at`. `urls` is wrapped exactly like the data key but with `info =
"trishool-weights-urls-v1" || "|" || model_release_id`; its plaintext is the canonical JSON
`{path: link}`, every link `https://`. The box then downloads from those links and does not use
`ciphertext_base_url`; without `urls` it uses `ciphertext_base_url` as before. When storage refuses
a link (HTTP 400, 401 or 403) or the set is within 2 minutes of `urls_expires_at`, the box sends
`weights_urls_request` for the release and waits up to 120 s for `weights_urls` (control key, the
same `urls` wrap) and resumes where it stopped (else `status.error_code` `weights_urls_timeout`,
`order_result.code` `unknown_model`). Three refused sets in a row fail the load
(`weights_links_refused`). A link is a credential: never logged. A `weights_urls` nobody is
waiting for is ignored.

### Long downloads: grants, resume, stalls†

A Hugging Face token and a set of signed links are each a **grant** of about 60 minutes; a
download may need many. Same rules for both:

- **Refresh:** the box asks for a new grant (`hf_ticket_request` or `weights_urls_request`) when
  the current one is 45 minutes old (15 minutes before its end), and at once when Hugging Face or
  storage refuses it (HTTP 400, 401 or 403).
- **Fresh proof per grant:** the platform may answer the ask with `grant_challenge`. The box then
  sends `evidence` for that `nonce`, bound to the release being loaded (the `load_model`
  binding), and waits for the grant. The platform answers `grant_refused` once the download
  window is over, the box is no longer proven, or the release was retired; the box stops the load
  (`status` `failed`, `error_code` `weights_grant_refused`, `detail.reason` the code;
  `order_result.code` `refused`). A grant sent straight after the ask, with no challenge, is
  accepted too.
- **Resume, never restart:** each file continues with HTTP `Range` from the last byte written
  under any new grant; files already complete stay and are re-checked by SHA-256. Only a server
  that ignores the range, or a file whose hash is wrong, starts that file again.
- **Stall:** no byte received for 5 minutes is a stall. The first stall gets one more try with a
  new grant (`status` step `download_stalled`); a second, 10 minutes without a byte, fails the
  load (`weights_download_stalled`). The bytes already downloaded stay on disk, so the next load
  order resumes from them.
- **Progress:** while downloading, `status` `starting` carries `bytes_done`, `bytes_total`,
  `files_done` and `files_total` in `detail`, at every step change and at least every 30 s.
  `bytes_total` is the sum of the release's file sizes, known before the first byte. Steps
  `downloading` and `download_resuming` also carry `bytes_per_s` (whole bytes a second over the
  last ~30 s; `null` until two readings) and `download_started_at` (unix seconds the load's
  download began). Later steps carry neither. Readers ignore detail keys they don't know.

### Settings-only wenc release†

`load_model.args.weights_release_id` (wenc only) names the release whose ciphertext the manifest's
files are: a settings-only release names its parent, and its signed manifest lists the parent's
files. The box keeps the plaintext under that id and decrypts with it, so files already on the box
are re-checked, not downloaded. `weights_key` is still wrapped to the load's own
`model_release_id`. Absent: `model_release_id`. An id that is not a valid release id is refused
(`bad_load_model`).

### Making room on the disk†

A box keeps the models it loaded under `models/<release id>` (wenc; a settings-only release uses
its parent's id) or `models/hf-<merkle root>` (Hugging Face). Before downloading, it frees what
the new model needs: the missing bytes plus 5 % of the model's size.

- `load_model.args.disk` says how (the platform decides it from the box's reported disk and signs
  it into the order). `keep` (or absent): delete older models that are not protected, least
  recently used first; never the model the engine serves. `replace`: always, room or not, stop
  the engine first (`status` `starting`, step `unloading_old_model`, then `deleting_old_model`; a running engine keeps its
  files open, so deleting them would free nothing), delete the model it served, then older
  unprotected models only if still needed, then download and start. Any other value refuses the
  order.
- `load_model.args.protect` lists model folder names the box must not delete (the roll-back model
  of an open update). Each is a release id or `hf-<merkle root>`; anything else refuses the order.
- Not enough room even so: nothing is deleted and the load fails with `status.error_code`
  `disk_full`. A disk that fills during the download also reports `disk_full`.
- A box that deletes models sends `status` `starting` with step `deleting_old_model` first; under
  `replace` it sends `unloading_old_model` before that, and deletes only once the engine has exited.
  Once the folders are gone it sends `status` `starting` with step `old_model_deleted` and
  `detail.bytes_freed` (int ≥ 0, the bytes the deleted folders held). It then checks the delete:
  the folders are off its model list (measured afresh, so the next heartbeat's `disk_models` no
  longer names them) and the free space grew by at least 90 % of what they held. Passed: step
  `delete_verified` with `detail.bytes_freed` (the measured gain) and `detail.free_bytes`.
  Failed: step `delete_verify_failed` with `error_code` `folder_still_there` (the load then fails
  with `delete_failed`; nothing is downloaded) or `freed_less_than_expected` (the download goes
  on; a real shortfall ends in `disk_full`), and `detail.bytes_expected` and `detail.bytes_freed`.
  The heartbeat `step` is `deleting` from `deleting_old_model` until the download starts.

`heartbeat` carries the data disk's size as `box_disk_total_gib` (next to `box_disk_free_gib`),
and `disk_models`: `{model folder name: bytes}` for every model folder on the disk, at most 64
entries, folder names as above, sizes ints ≥ 0. `disk_models` goes in the line's first heartbeat
and again only when the list changes. The box measures it afresh for every heartbeat, so a
download in progress shows its folder growing and a deleted folder leaves the list at the next
heartbeat. The hub accepts both before any box sends them. A hub
from before 9 Dec 2026 closes the line on an unknown object field (`bad_field`); later hubs
ignore unknown heartbeat fields (see `body` above).

**Update step.** While the box is draining for a model switch or starting a model, its
`heartbeat` names its current `step`, one of, in order: `finishing_requests` (draining; `in_flight`
says how many are left), `unloading` (stopping the engine), `deleting` (old model files, `replace`
only), `downloading`, `checking_files` (hashes), `loading` (engine starting), `self_test` (kept for
a check after the engine starts). While `downloading` it adds `bytes_done` and `bytes_total` (ints
≥ 0). A box only sends the steps it does; any other `step` value is `bad_field`. Serving or idle:
no `step`. Missing `step` means none, so a box without it reads as before; the hub must accept the
three fields before any box sends them.

### Hugging Face weights†

When `load_model.args` carries `weights`, the weights come from Hugging Face at a pinned commit and
the signed manifest's `files`, `chunk_size` and `ciphertext_base_url` are not used (the platform
sends `files: []`); `engine_settings` still comes from the signed manifest, and the order's
control-key signature covers `weights`. Without `weights`, `load_model` is the wenc flow above,
unchanged.

`weights` = `{source: "hf_public" | "hf_private" | "hf_gated", repo: "org/name", commit: 40 lowercase hex,
merkle_root: 64 lowercase hex, manifest: [{path, size, sha256}]}`, `manifest` sorted by `path`
(bytewise) with at least one file. The Merkle root:

```
leaf_i = SHA-256( "trishool-weights-v1" || 0x00 || path (UTF-8) || 0x00 || sha256 (32 raw bytes) )
parent = SHA-256( left || right ); an odd node at any level is promoted unchanged
root   = the last node; with one file, root = that leaf
```

The box refuses (`refused`, `status.error_code` `bad_weights`) a block that is malformed, has an
unsafe path, or whose manifest does not give `merkle_root`. After the `evidence`, it downloads each
file it does not already hold from `https://huggingface.co/{repo}/resolve/{commit}/{path}`
(resumable, retried with back-off, a few files at a time) onto its encrypted disk, in a folder
named by `merkle_root`, and checks each SHA-256. A file with a wrong hash is deleted and
downloaded once more; a second mismatch fails the load (`status.error_code` `weights_mismatch`,
`order_result.code` `weights_hash_mismatch`) and the box does not serve. The root is recomputed
from the hashes read. A release with the same `merkle_root` as files already on the box (a
settings-only release) downloads nothing. Progress `status` steps: `checking`, `downloading`,
`download_resuming`, `retrying_file`, then `weights_verified` (N/N files and the root match) or
`weights_reused`; their `detail` carries `bytes_done`, `bytes_total`, `files_done`, `files_total`.

The box then reports the root (hex) as `detail.weights_root` in every `status` whose state is
`active`, as the top-level `weights_root` of each `heartbeat` while active, and as `weights_root`
in a v2 receipt.

`hf_gated` also carries `resource`: the Hugging Face account name whose gated-repo access the
token uses; no other source carries it (else `bad_weights`). `hf_gated` follows the `hf_private`
rules below, except that the token exchange's `resource` is `weights.resource`, not the repo.

`hf_private` and `hf_gated` only: a box without a TEE refuses (`refused`, `status.error_code`
`private_needs_tee`). After it accepts the `evidence`, the platform answers with `hf_ticket`
instead of `weights_key`. `ticket` is the OIDC ticket (a JWT, about 5 minutes) wrapped exactly like
`weights_key` but with `info = "trishool-hf-ticket-v1|" || model_release_id`; its plaintext is the
ASCII JWT. The box swaps it at once at `POST https://huggingface.co/oauth/token` (a JSON body,
`Content-Type: application/json`:
`grant_type: "urn:ietf:params:oauth:grant-type:token-exchange"`,
`subject_token_type: "urn:ietf:params:oauth:token-type:id_token"`, `subject_token: <ticket>`,
`resource: <repo>`) for a read-only token for that repo (60 minutes, no refresh), and downloads
with it.
When the token is about to run out, or Hugging Face refuses it, the box sends `hf_ticket_request`
for the release and waits up to 120 s for a new `hf_ticket` (else `status.error_code`
`hf_ticket_timeout`, `order_result.code` `unknown_model`). Three refused tokens in a row fail the
load (`hf_access_denied`). The ticket and the token stay in memory only and are never logged.
An `hf_ticket` nobody is waiting for is ignored.

### Manifest†

`{model_release_id: str, files: [{path, size, sha256, chunks}], chunk_size: int,
ciphertext_base_url: str, engine_settings: object}`. `manifest_sig` is the unpadded base64url
Ed25519 signature, by the control key, over the bytes `trishool-manifest-v1\n` followed by the
canonical JSON of the manifest (keys sorted, no spaces, UTF-8). `engine_settings` obeys
the no-float rule: a fractional value travels as a string (`"gpu_memory_utilization": "0.5"`),
which the box parses. A JSON float makes the box drop the whole `order`.

### `weights_key`†

The platform sends it after it accepted the `evidence` for a `load_model` order. It wraps the
release's data key to the `kex_key` the box declared: `epk` is an ephemeral X25519 public key
(unpadded base64url); the key-encryption key is `HKDF-SHA256(X25519(epk, box_kex), salt =
epk || box_kex_public, info = "trishool-weights-key-v1|" || model_release_id)`; `ct` is the
AES-256-GCM encryption of the data key under that key with the 12-byte `nonce` and
`model_release_id` as associated data. `nonce`, `epk` and `ct` are unpadded base64url.

### Evidence binding†

The hardware proofs must contain a value that depends on the challenge, the session key and
the release, so a captured proof cannot be replayed on another session:

```
field(x)      = 4-byte big-endian length of x, then x
report_data   = SHA-256( field("trishool-report-data-v1") || field(nonce, UTF-8 text)
                || field(session key, 32 raw bytes) || field(model_release_id or "none") )
TDX report_data (64 bytes) = report_data || 32 zero bytes
GPU nonce (32 bytes)       = SHA-256( "trishool-gpu-nonce-v1" || report_data )
```

`nonce` is 1 to 256 bytes. For a `challenge` the release is `none`; for a `load_model` order it
is that order's `model_release_id`; for a `recheck` it is the release the box has loaded, or
`none`. The platform recomputes `report_data` and compares it with `evidence.report_data`, with
the report data inside the TDX quote and with the GPU nonce.

**Binding 2 (15 Dec 2026).** A box that declares `binding: 2` binds the engine its launcher runs
too, so a quote taken after an engine update names the updated engine:

```
report_data   = SHA-256( field("trishool-report-data-v2") || field(nonce, UTF-8 text)
                || field(session key, 32 raw bytes) || field(model_release_id or "none")
                || field(engine release_id, UTF-8 text) || field(engine digest, UTF-8 text) )
```

TDX report data and the GPU nonce are made from it exactly as above. The engine is
`evidence.engine`: read from the launcher afresh for every proof (an engine the compose itself
runs is release `compose` with the compose's digest). The platform recomputes by the binding the
box declared at join: binding 2 without `engine`, or binding 1 with one, is refused. It accepts
the engine digest when it is the measured compose's engine or the digest of an admin-signed engine
release for that box. Binding 1 is unchanged.

**Binding-1 fallback (23 Dec 2026).** A binding 2 box whose launcher gives no answer in time (3 s)
about the engine it runs does not go without a proof: it sends a binding 1 proof (no `engine`,
`report_data` by binding 1) with `binding_fallback` naming why, and logs
`proof_binding_fallback`. The platform checks that proof as binding 1 and logs
`box.proof_binding_fallback`; the proof's checks show it as binding 1 (no engine bound). It is
never silent and never covers an answer: a launcher that names an engine is bound as it is (an
engine the platform does not accept stays a refusal), and one that answers with no engine is
`engine_unknown`. `binding_fallback` with an `engine`, or from a binding 1 box, is `bad_evidence`.

### Status†

`status.state` is one of `booted`, `hardware_verified`, `starting`, `active`, `draining`,
`failed`: only the box's own lifecycle, never the platform's states. `step` is a short machine
word (`proof`, `engine_starting`, `engine_ready`, …) and `error_code` a short machine word
(`""` when none); both are `""` when empty. The box sends `status` when its state changes, when
loading weights makes progress, once after `admitted`, and on every 4th heartbeat with
`detail.gpu_health`. When the state becomes `active`, and after every engine restart, `detail`
also carries `engine` when the box can read it: `{name: "vllm" or "sglang", version: str,
block_tokens: int, capacity_tokens: int, cache_events: bool}`. A missing `engine` is not an error.
If the engine process exits while the box is `active`, the box sends `status` with state
`failed` and `error_code` `engine_crash` within 30 s.

**Stuck engine (13 Dec 2026).** A stuck engine is judged by activity, never by how long one answer
takes; a slow engine is never failed.
- While `active`, every 10 s the box reads the engine's `/health` (2 s timeout) and its prompt
  and generated token counters (`/metrics`). With requests in flight and no counter moved for
  30 s (an unreadable `/metrics` is no progress), or `/health` failing 3 times in a row, the box
  sends `status` `failed` with `error_code` `engine_hung` and heals as after `engine_crash`
  (the platform takes it out of routing at once; a ready check comes before it serves again).
  With nothing in flight the 30 s clock does not run. This holds from the moment the box is
  `active` again, after an update as after joining.
- While the engine restarts by itself after a crash while serving (its one automatic restart;
  an engine exit with code 0, such as vLLM's after `EngineDeadError`, is a crash too), a failing
  `/health` is that restart, not a hang: no `engine_hung` and no second restart. Once it is back
  the box says `engine_restarted` as usual. Past the engine's start wait the check applies again.
- Every engine start is watched the same way: joining, a model switch (also a rollout or a
  rollback), a settings change, a `restart_engine` order and a self-heal. While the engine
  starts, no sign of life for 10 min (GPU memory, GPU
  use ±5 points or power ±10 W, engine CPU time rising by at least 1 % of one core, phase or its
  counter) restarts the engine once (step `engine_restart`); 10 more minutes without one fails
  the start with `error_code` `engine_start_stalled` and stops the engine. A start that keeps
  its CPU busy (a compile, a cold CPU start) is never stalled; the start deadline still applies.

**Status steps.** Every `step` a box sends is one of these (loud steps, 9 Dec 2026); a box
only sends the steps it does. The heartbeat word is the `heartbeat` `step` shown while Draining or
Updating ("–": none).

| Step | Heartbeat word | Meaning |
|---|---|---|
| `switching_model` | `finishing_requests` | draining answers before a model switch |
| `proof` | – | sending the hardware proof for a load |
| `unloading_old_model` | `unloading` | stopping the engine before deleting its model |
| `deleting_old_model` | `deleting` | deleting old model folders to make room |
| `old_model_deleted` | `deleting` | old model folders gone; `detail.bytes_freed` |
| `delete_verified` | `deleting` | the deleted folders are gone and the room is measured |
| `delete_verify_failed` | `deleting` | the delete check failed; error_code says why (folder_still_there fails the load) |
| `checking` | `checking_files` | checking file hashes |
| `downloading` | `downloading` | downloading weights |
| `download_resuming` | `downloading` | a file resumes from its last byte |
| `retrying_file` | `downloading` | a file failed its hash and downloads once more |
| `download_stalled` | `downloading` | no bytes for 5 min; asking a new grant once (10 min fails) |
| `ready` | – | wenc weights downloaded and checked |
| `weights_verified` | `loading` | Hugging Face files and root match |
| `weights_reused` | `loading` | files already on the box; nothing downloaded |
| `engine_starting` | `loading` | the engine is starting |
| `engine_adopted` | `loading` | an engine still running from before is taken over |
| `engine_settings` | `loading` | the engine restarts with new settings |
| `engine_restart` | `loading` | the engine restarts (order or self-heal) |
| `engine_up` | `engine_starting` | the engine is ready and its health probe passed |
| `warm_up` | `engine_starting` | a warm-up try runs: `detail.attempt`; repeats add `detail.elapsed_ms` |
| `warm_up_cut` | `engine_starting` | a warm-up try was cut: `detail.attempt`, `after_ms`, `reason` |
| `warmed_up` | `engine_starting` | the engine answered its warm-up: `detail.attempt`, `took_ms` |
| `engine_ready` | – | the engine serves; state `active` |
| `engine_swap` | `engine_starting` | v1 box: the launcher swaps the engine container to a release by digest: `detail.release_id`, `engine_digest` (the target) |
| `engine_rolled_back` | – | v1 box: that release failed its first answer (or a restart cut the swap off) and the kept engine serves again; `error_code` `engine_release_failed`, `detail.release_id` (the failed one), `engine_digest` (the running one) |
| `engine_rollback_failed` | – | v1 box: the rollback failed too; state `failed`, `error_code` `engine_release_failed` |
| `training_open` | – | v1 box: a training claim is open and the engine is stopped on purpose; state `training` |
| `training_closed` | `engine_starting` | v1 box: training container recreated, scratch deleted and checked (`detail.scratch_files`); the engine starts again. With `error_code` `training_wipe_failed` files may remain. A restarted agent sends that again, in the box's current state, while the launcher still holds the failure, then its usual status |

**Engine start-up steps (13 Dec 2026).** Every engine start (a join, a model switch for a
rollout or rollback, a settings change, an engine restart or self-heal) goes
`engine_starting` (or `engine_adopted`, `engine_settings`, `engine_restart`) → `engine_up` →
`warm_up` → `warmed_up` → `engine_ready`. The warm-up question is only ever sent after
`engine_up`. A cut try is `warm_up_cut` (`reason` `timeout` or `unreachable`), then the next
`warm_up` with the next `attempt`. An engine that refuses a try (still loading) is retried every
poll without a new step. The warm-up limit: a running try is never cut before the start
deadline, on CPU and GPU; a dev box may cut each start's first try at
`TRISHOOL_WARM_UP_FIRST_TRY_S`. While a try runs, the box's regular start status (every 30 s, or
at once on a new engine phase) repeats `warm_up` with `elapsed_ms`: a rising time is progress,
not a stuck step. A box from before these steps sends `engine_starting` until `engine_ready`.

**No silent failure.** A `failed` status always carries an `error_code`, also the one a box
re-sends after `admitted`: the box repeats the code of its last failure. Codes added 9 Dec 2026:
`engine_heal_gave_up` (the engine crashed while serving and three restarts in a row failed; the
box stays failed until an order), `line_dropped_during_proof` (the line dropped while the box sent
its proof), and the engine supervisor's own refusals of a start in place of a bare
`engine_crash` (`spawn_failed`, `engine_file_failed`, `bad_generation`, `bad_model_dir`,
`model_dir_outside_data`, `trust_remote_code`, `bad_settings`). A box whose engine misses
`engine_start_timeout` stops it, so it never turns ready later unreported.

When the engine exits during start-up (before it is ready), the `failed` status with
`error_code` `engine_crash` may carry `detail.crash`, a short safe reason (optional; an older
box sends none, and a missing `crash` is not an error):

    {"reason": "gpu_out_of_memory", "exit_code": 137, "signal": "sigkill",
     "numbers": {"tried_mib": 2048, "gpu_free_mib": 1075, "weights_mib": 52470}}

- `reason`: `gpu_out_of_memory`, `kv_cache_too_small`, `max_model_len_too_large`,
  `unsupported_architecture`, `unknown_setting`, `bad_setting_value`, `weights_missing`, or
  `unknown` (no known line; then only the exit code is sent).
- `exit_code`: 0–255, shell style (a signal N is 128 + N, so SIGKILL is 137).
- `signal` (optional): `sigkill`, `sigsegv`, `sigabrt`, `sigterm`, `sigbus`, `sigill` or
  `sigfpe`.
- `numbers` (optional, never with `unknown`): only these names, each an integer from 0 to
  1,000,000,000 (memory in MiB, lengths in tokens): `tried_mib`, `gpu_total_mib`,
  `gpu_free_mib`, `kv_needed_mib`, `kv_available_mib`, `kv_cache_mib`, `weights_mib`,
  `max_model_len`, `derived_max_len`, `estimated_max_len`, `kv_tokens`, `host_mem_peak_mib`.

The box matches only the engine's start-up output against a fixed list of known failures and
sends the reason code and numbers from it, never the engine's text; nothing the engine prints
after it became ready is read. A receiver drops a `crash` of any other shape and keeps the
status.

### Request payload†

`request.payload` is the customer's chat request as JSON text, plus one key set by the
platform: `"trishool": {"client_nonce": str or null, "cache_salt": str, "prefix"?: list,
"activation_capture"?: bool}` (the last one: see "Activation capture" below).
`trishool` may contain only those keys. `tier` is refused the same way as any other unknown
key. `cache_salt` is required and non-empty: one value per customer, set by the platform. The
box copies it onto the engine request as `cache_salt` and ignores any `cache_salt` the customer
put at the top of the payload. `prefix`, when present, is at most 16 entries
`{fp: 32 lowercase hex, msg: int, end: int}`. Each entry covers every tool definition, every
message before index `msg`, and the first `end` characters of message `msg`. Text parts are
joined; an image or file part is included only when it sits before that cut. A payload without
`trishool`, without `cache_salt`, or with other keys inside `trishool`, is not a request the box
can serve (`failed` `engine_error`). The box removes `trishool` before the payload reaches the
engine.

**Activation capture (31 Dec 2026, research boxes only).** The platform sends
`"activation_capture": true` only for a request it granted, and only to a model release whose boxes
run an agent that knows the key: an older agent refuses it as any unknown key (`failed`
`engine_error`). Never on a sealed request, a resume, an image or a proof request (`failed`
`invalid_input`). The box runs the prompt under a fresh one-use cache salt, and after the engine's
last event of a completed answer sends one more event with `choices: []` and
`"activation_capture": {"status": "ok", "layers", "position", "shape", "dtype", "encoding", "data"}`,
or `{"status": "unavailable"}`. It holds that request's own final-prompt-token states and nothing of
any other request. The receipt does not cover it: `resp_sha256` stays over the answer text. A box
never sends the event unasked, and the platform removes one it did not ask for.

Every other payload field is passed to the engine, except these. `model` is set to the served
model. `stream` is `true`. `n` is 1. `cache_salt` comes from `trishool.cache_salt` only.
`stream_options` is passed through, with `include_usage` added when that key is missing, and
`continuous_usage_stats` kept. These fields are always removed and never forwarded:
`chat_template`, `kv_transfer_params`, `priority`, `request_id`, `mm_processor_kwargs`. A field
such as `chat_template_kwargs`, `parallel_tool_calls`, `user`, `reasoning_effort`, or
`logit_bias` is forwarded. The box does not prepend a system message. A request that offers no
tools (none listed, or `tool_choice` `"none"`) also gets `bad_words: ["<tool_call>"]`, so the
model writes its answer as text instead of an invented tool call the engine would strip (B5).

**Earlier answers that quote think tags (28 Dec).** An earlier `assistant` message whose text
holds a literal `</think>` and that has no string `reasoning_content` reaches the engine with
`reasoning_content` set: `""`, or, when its text starts with `<think>`, the text up to the first
`</think>` (and `content` the rest). GLM chat renderers otherwise keep only the text after the
last `</think>` of such an answer. Every other message, and the last message of a resumed
answer, is unchanged. The same holds for plain and sealed requests (it runs after decryption).

**Reasoning effort (28 Dec, sealed requests only).** A release's `engine_settings` may carry
`reasoning_effort_map` (an object whose keys are among `low`, `medium`, `high` and whose values
are among `low`, `medium`, `high`, `max`), `reasoning_effort_default` (`low`, `medium` or
`high`) and `can_disable_thinking` (boolean). They are the box's, never engine flags, so a
change to them reaches a serving box with no engine restart (1 Jan 2027, see
[Served name update](#served-name-update)). When any
of them is present, a sealed request's level (`reasoning_effort`, else `reasoning.effort`) or,
when it names none, `reasoning_effort_default` goes through the map and reaches the engine as
`reasoning_effort`. A level the map doesn't name is refused `invalid_input`. With
`can_disable_thinking` false, `"none"` and `chat_template_kwargs.enable_thinking: false` are
refused `invalid_input`. A plain request is unchanged (the gateway already sent the engine's word),
unless its `rules` carry `customer_effort` (2 Jan 2027, see [Request gate](#request-gate)): then
the customer's own level, or the default when it is `null`, goes through the map exactly as for a
sealed request and replaces the gateway's `reasoning_effort`, so engine-only levels such as `max`
reach plain requests too and a live change to the map reaches them at once.

#### Request gate

31 Dec 2026. The model's request rules, checked by the box on every request, plain and sealed
alike, so a sealed request is refused, or changed, exactly as the platform treats a plain one.
Only to a box that declared `request_gate`, the platform adds `rules` to `request` and
`e2e_request`: the rules of the release it picked, as it checks them itself, so a staff change
reaches the next request with no order and no change to the manifest or settings digest.

`rules` is an object with `v: 1` and any of:

| key | value | rule |
|---|---|---|
| `images` | `{"allowed": bool, "max_count": int >= 0}` | count the `image_url` parts of every message: any on `allowed` false, or more than `max_count`, is refused. When the release sets the engine's own `limit_mm_per_prompt` lower, more than that is refused instead, with it as `limit`, so the engine's own refusal never reaches the customer |
| `max_output` | int >= 1 | `max_tokens` and `max_completion_tokens` above it are lowered to it, never refused |
| `efforts` | list of distinct levels among `none`, `minimal`, `low`, `medium`, `high`, `max` | a level the request names (`reasoning_effort`, else `reasoning.effort`) outside the list is refused |
| `can_disable_thinking` | bool | false: a level of `none` or `minimal`, or, with no level, `chat_template_kwargs.enable_thinking: false`, is refused (before the list) |
| `customer_effort` | one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `null` | plain requests only (2 Jan 2027): the level the customer named (`null`: none), before the gateway mapped it. The box maps it by the release's effort settings (see **Reasoning effort** under Requests) instead of keeping the gateway's word. Not a rule: it never refuses |

A key left out is no rule. A key the box doesn't know is ignored: the platform adds rules only as
new keys and changes a rule's meaning only with a new `v`. Anything else (another `v`, a wrong
type, a negative count, an unknown or repeated level) is `bad_field`. With no `rules` sent, only
the output cap applies, at 131,072. The rules are checked in the order images, thinking, levels,
after the request is opened and before anything reaches the engine.

A refusal is `failed` with code `request_refused` and `rule`: `images_disabled`,
`too_many_images` (with `param` `messages`, `limit` and `got`), `thinking_always_on` (with
`param`, the field that decided) or `effort_disabled` (with `param` and `value`, the level).
`param` is one of `messages`, `reasoning_effort`, `reasoning.effort`,
`chat_template_kwargs.enable_thinking`; `value` a known level; `limit` and `got` ints >= 0.

The box's own field checks (the allow-list, the same as the platform's on a plain request) refuse
a body the same way, plain and sealed, but only when the request carried `rules` (to an older
platform they stay `invalid_input`). Every failing field is `invalid_param` with `problems`: 1 to
64 objects `{param, got?, required?}`, sorted by `param` and each `param` once, where `param` is
the field's JSON path (`temperature`, `chat_template_kwargs.thinking_budget`, `tools[1]`,
`messages[0].content[2]`), `got` the integer sent where the platform's words show it (any int),
and `required: true` a required field missing or null; `invalid_param` has no `param` of its own.
With no field failing, the first content part in message order that the engine can't take is
`content_part`, or `image_not_data` for an image sent as a link, both with `param` `messages`. On
a sealed request the body's fields are read before they are compared with `headers`, so a bad
`stream` or `max_tokens` is the customer's `invalid_param`, not `e2e_header_mismatch`. With rules,
a sealed level the release's `reasoning_effort_map` doesn't name is served at the template's
default, as a plain one; `xhigh` is `high`, and an unknown level where the map has no `high`.

These fields appear only beside `request_refused`; anything else is `bad_field`. Only the rule's
name, the field paths and numbers leave the seal, and only on that refusal. The platform words the customer's error
from them exactly as for a plain request (vectors `request_gate_v1.json`, in both repos), and
neither retries it nor counts it against the box.

### Sealed requests†

A normal `request` is unchanged. A sealed request is a separate hub message, `e2e_request`.
The hub copies the blob layout and the HKDF labels below. It does not rebuild them. On an
encrypted line `e2e_request.sig` is `""` and is not checked.

`e2e_request` carries `request_id`, `blob` (standard base64, with padding), `headers`, and
`trishool`. `trishool` is the same object as on a normal payload (`client_nonce`, `cache_salt`,
optional `prefix`). `headers` is exactly `{model: str, max_tokens: int, body_bytes: int,
stream: bool, path: str}`.

The blob is raw bytes `ct (1088) || nonce (12) || ciphertext || tag (16)`. `ct` is an
ML-KEM-768 ciphertext. `nonce` is 12 random bytes and is the ChaCha20-Poly1305 nonce. The tag
is the last 16 bytes. There is no associated data. The plaintext is gzip of a JSON object
(gzip wrapper, wbits 16+15). HKDF-SHA256 derives the 32-byte key with salt `ct[0:16]`.

| Job | info |
|---|---|
| request | `e2e-req-v1` |
| whole answer, not streamed | `e2e-resp-v1` |
| streamed answer | `e2e-stream-v1` |

The box decapsulates with the current end-to-end private key, then the previous one while that
key is still inside its one hour. It stops gunzip at 64 MiB. A truncated blob, a bad tag, a
gzip error, or output past 64 MiB is `failed` `e2e_open_failed`. No plaintext is kept. The
SHA-256 of `ct` is remembered per private key, for that key's life, and only once the
request is admitted ([Admission](#admission)): a capsule refused with `overloaded` may be sent
again and is served then. A repeat of an admitted capsule is `failed` `e2e_replay` and is not
served; of two copies admitted at once exactly one runs. A failed open does not record the
hash. Nothing opened is kept after a refusal; each try decrypts again.

The JSON object holds the customer's chat body plus `e2e_response_pk` (standard base64 of the
customer's ML-KEM-768 public key) and, when the customer sent one, `cache_salt`. Both are
removed and are not passed to the engine. Then:

- The body `model` must equal the loaded served model name (after a
  [served name update](#served-name-update), its public name), or one of the `served_aliases`
  the last `load_model` or `served_name_update` of the loaded release gave, before its
  `aliases_until` when it has one. No model loaded is `e2e_model_mismatch`, and so is any
  other name. `served_aliases` is 0 to 4 names of the served-name shape (letters, digits and
  `. _ / : -`, starting with a letter or digit, up to 128); a renamed model's public id is one.
  The list is signed with the order and is outside the manifest, so `manifest_hash` and the
  settings digest do not change. The box keeps it per release: a later load of another release
  does not carry it over. The engine is still asked under the manifest's `served_model_name`.
- `headers.model` must equal the body model. `headers.body_bytes` must equal the length of the
  gunzip output. `headers.stream` must equal the body `stream` flag (absent means false).
  `headers.path` must be `/v1/chat/completions`. If the body has neither `max_tokens` nor
  `max_completion_tokens`, the box sets `max_tokens` to `headers.max_tokens`. If either value
  is greater than `headers.max_tokens`, the box refuses. Any of these disagreements is
  `e2e_header_mismatch`.
- The platform salt is `trishool.cache_salt`. When the sealed body also had `cache_salt`, the
  engine `cache_salt` is hex(SHA-256(platform salt as UTF-8, one `0x00` byte, customer salt as
  UTF-8)). When it had none, the engine gets the platform salt alone. Neither salt is logged.
- The request then follows the same rules as a normal request: forwarded parameters, the
  required platform salt, and image limits as sizes only. The agent does not decode images. A
  broken image is still `invalid_input` from the engine text.

The box still streams from the engine. It seals the answer to `e2e_response_pk` with a fresh
ML-KEM-768 encapsulation. Pieces are not gzipped on their own. The whole non-streamed answer
is gzipped once, the same way as the request. The nonce on that answer is 12 random bytes.
One `chunk` carries `{"e2e": base64(ct || nonce || ciphertext || tag), "usage": {...}}`, where
`e2e` is standard base64 of the sealed chat.completion JSON the box assembled.

A sealed request asks for a TOPLOC proof inside its sealed body (`provider.require_proof`), never
in a readable field, so the hub and gateway cannot tell which requests want one. When the release
sets `toploc_layer`, the whole sealed answer's chat.completion carries the proof as its `proof`
member (`{"toploc": {...}}`, the same as a plain answer's last chunk), and the receipt's
`toploc_commitment` is `sha256:` of that member's canonical JSON. A sealed stream carries the
same proof once, in its end piece (v1.1, below); a v1 box makes none for a stream, and its
commitment is null.

**Running usage.** For a sealed request the box asks its engine for `continuous_usage_stats`,
whatever the sealed body says, so usage objects on a sealed stream carry the running counts.
The platform can't count sealed text: a sealed stream that is cut is billed from the last of
these (its input and cached counts, and the larger of its output count and the pieces
delivered).

A streamed answer uses one key for the whole answer. The first chunk is
`{"e2e_init": base64(ct)}`. Each content piece is
`{"e2e": base64(nonce || ciphertext || tag)}`. That nonce is the piece number 0, 1, 2, … as
12 big-endian bytes, and the plaintext is the token text, not gzipped. Usage events stay
readable JSON `{"usage": {...}}` and are not sealed. The last sealed piece is the UTF-8 text
`[DONE]`, the next number, in the same `e2e` object. The box drops the engine's `[DONE]` on a
normal request. On a sealed stream it seals `[DONE]` and sends it. `done` still carries the
receipt. The request key and the response shared secret are wiped when the answer finishes
or fails.

**Stream end piece (v1.1).** A v1.1 box sends one more object on every finished sealed stream,
after the last text piece and before the sealed `[DONE]`:
`{"usage": {...}, "e2e_end": base64(nonce || ciphertext || tag)}`. It is sealed with its own
key, HKDF-SHA256 over the stream's ML-KEM shared secret with salt `ct[:16]` and info
`e2e-stream-end-v1.1`, used once, so its nonce is 12 zero bytes. The text pieces' numbers are
unchanged and `[DONE]` keeps the next number. The plaintext is the canonical JSON (sorted keys,
no spaces, UTF-8) of `{"finish_reason", "usage", "toploc_commitment", "proof"}`: `proof` is the
whole answer's `{"toploc": {...}}`, present only when the request asked and the proof was made,
and `toploc_commitment` is the receipt's value (`null` without a proof). One stream has at most
one end piece; a second is refused, and one that does not open is `e2e_open_failed`. The
readable `usage` beside it is the same object the box already sent: a v1 reader skips any object
with `usage` and no `e2e`, so it still opens the stream, and the gateway bills as before. A
stream from a v1 box has no end piece: the customer reads that as no proof, never a failure.
The vector `e2e_stream_end` has every byte.

**Delta pieces (v1.2).** A text piece carries only the answer text, so a v1 stream has no
reasoning and no tool calls. A customer that wants them adds `"e2e_delta": true` to the sealed
body of a streamed request. The box removes it before the engine sees it (any value other than
`true` or `false` is `e2e_open_failed`). It is inside the seal, so the hub and gateway cannot
tell who asked, and a box older than v1.2 drops it as an unknown field and sends text pieces as
before. When asked, a v1.2 box sends each engine event of choice 0 as one piece:

- only answer text and no finish reason: a text piece, exactly as in v1;
- anything else it carries (`reasoning_content`, `reasoning`, `tool_calls`, a finish reason):
  a delta piece. Its plaintext is the byte `0xff`, which UTF-8 text never contains, then the
  compact JSON (no spaces, UTF-8) of `{"delta": {...}, "finish_reason": "..."}`. `delta` holds
  only the fields that event carries, under the engine's own names (`content`,
  `reasoning_content`, `reasoning`, `tool_calls`), the way a plain stream's chunk has them;
  `finish_reason` is present only on the event that has one;
- an event with none of them (the role-only first event, a usage event): no piece.

Piece numbers, the end piece and the sealed `[DONE]` are unchanged. A customer reads a piece whose
first byte is `0xff` as a delta piece and any other as text, so the same reader opens a v1 box's
stream and a v1.2 box's. Without `e2e_delta` a v1.2 box sends text pieces only. A whole
(non-streamed) sealed answer needs no ask: its message carries `reasoning_content` and/or
`reasoning` (the engine's names, as a plain whole answer) beside `content` and `tool_calls`.
The receipt's `resp_sha256` is unchanged: answer text and tool calls, never reasoning
([Receipts](#receipts)). The vector `e2e_stream_delta` has every byte.

A box whose process has SSH CA keys does not open the blob. It answers `failed`
`e2e_not_confidential`. The platform does not retry `e2e_replay`, `e2e_model_mismatch`,
`e2e_header_mismatch`, `e2e_open_failed`, or `e2e_not_confidential`, and it does not count them
against the box. The box only sends the code.

### Heartbeat and cache reports†

A heartbeat is sent every `heartbeat_s` (15 unless `admitted` says otherwise) and may arrive early,
at most once a second, when `kv_cache_pct` has moved 10 points. `kv_cache_pct` is the engine's
cache use rounded up, or 100 when the engine cannot be read. `queued` is requests waiting in the
engine. `gpu_errors` is the count of new uncorrectable ECC errors plus new Xid errors since the
previous heartbeat, summed across GPUs (Xid stays 0 while the box cannot read the kernel log).
`gpu_slowdown_ms` is how many milliseconds any GPU spent slowed for power or heat since the
previous heartbeat, the largest of the GPUs.

`cache_report` lists fingerprints the box now fully holds and fingerprints it dropped. At most
one a second, changes only, at most 2 000 per list. The first after `admitted` is a snapshot of
everything held. Only fingerprints from the last 24 hours are kept. The lists are fingerprints,
never tokens or text. The release's `engine_settings.cache_events` turns the engine's cache
events on or off. When it is off, the box sends no `cache_report` and still serves. When it is
on, the events are published on the engine container's internal network (`tcp://*:5557`, topic
`kv-events`) and that port is not published.

The box decides held and dropped as follows. It keeps an index of cached blocks from the engine's
events (hash, parent hash, token ids), deletes a block when the engine removes it, and clears the
index when the engine clears its cache or restarts. For each fingerprint it rebuilds the covered
part and tokenizes it with the engine's chat template, leaving the last message open (`/tokenize`
with `add_generation_prompt: false` and `continue_final_message: true`). With length L,
`n = floor((L − 4) / block_tokens)`; an entry with `n` of 0 is skipped. After the request's first
chunk it tokenizes the full prompt once and walks the index from the first block. If the walk
reaches block `n`, the fingerprint is held and block `n`'s hash is remembered. Two matching
chains are both remembered. It is dropped when any remembered block `n` is removed, the cache is
cleared, the engine restarts, or 24 hours pass since the fingerprint was last seen. If events are
off, nothing matches, or the tokenizer is unavailable, the box reports nothing.

Both engines are read into those same fields:

| | vLLM | SGLang |
|---|---|---|
| cache salt | request field `cache_salt` | request field `cache_salt`, separate from `extra_key` |
| cache use | `vllm:kv_cache_usage_perc` (0–1) | `sglang:token_usage` (0–1) |
| waiting | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` |
| cached tokens on an answer | `usage.prompt_tokens_details.cached_tokens` | `cached_tokens` on the usage object, and `sglang:cached_tokens_total` |
| block size | `block_size` on `vllm:cache_config_info` | `sglang:page_size` |
| capacity | `block_size` × `num_gpu_blocks` | `sglang:max_total_num_tokens` |
| cache events | `--kv-events-config` with `enable_kv_cache_events` | `--enable-kv-cache-events` and `--kv-events-config` when the build has it |

vLLM frees a chain's blocks from the end. SGLang's radix cache evicts leaves, so a chain loses
its tail before the blocks it opens with. Watching block `n` means the same thing on both.

### Engine log†

A box sends its engine's whole log to the platform, always: start-up and serving, never only a
start-up tail (settled 13 Dec 2026). The engine runs with request logging off, so its log holds
no prompts or answers. Before a line leaves the engine container a guard withholds what a source
audit of the pinned engine found can carry request text (whole records, an exception's message;
frames and the exception's type stay), cuts a line past 2 000 characters, caps the rate (a
256 KiB burst, then 32 KiB a minute) and keeps a redrawn progress bar at most every 5 seconds.
Nothing goes silently: a line starting `[trishool] ` says how many lines were withheld or dropped.
The box adds its own lines the same way (`[trishool] engine_state=…`, `phase=…`,
`engine_exit code=… signal=…`).

`run` names one run of the engine supervisor (a new one after the engine container restarts);
`lines` are that run's lines `seq`, `seq`+1, … in order, each the time the engine printed it
(unix milliseconds, 13 digits), a space and the text. A box sends at most one `engine_log` every
2 seconds while lines are waiting, and sends again lines it already sent after it restarts: the
platform keeps one copy per (`run`, `seq`) and treats a gap in `seq` as lines lost. The log is
diagnostics only: it never changes routing or scoring, and an older platform ignores it.

### Receipts†

`done.receipt` is a JSON object signed by the session key. All fields are present:

| Field | Type |
|---|---|
| `v` | `trishool-receipt-v1` |
| `receipt_id`, `request_id`, `server_id`, `worker_id`, `attestation_id`, `box_release_id`, `model_release_id`, `weights_manifest_hash` | string. `worker_id` is the box's `server_id` (one box is one worker) |
| `session_key_id` | `ed25519:` and the first 32 hex characters of the SHA-256 of the session public key |
| `client_nonce`, `patch_id`, `toploc_commitment` | string or `null` (`client_nonce` at most 64 bytes UTF-8) |
| `tokens` | `{input, cached_input, output}` integers ≥ 0 |
| `times` | `{received_at, first_token_at (or null), finished_at}` ms |
| `outcome` | `completed` or `interrupted` |
| `finish_reason` | `stop`, `length`, `tool_calls`, or `null` (required for `completed`) |
| `sig` | signature over `trishool-receipt-v1\n` plus the canonical JSON of the receipt without `sig` |

`attestation_id` is the `report_data` (hex) of the evidence the box was admitted with; the
platform keeps `{attestation_id, session key, nonce, model_release_id, report_data, verdict,
admitted_at, revoked_at}` for it. A reconnect with the same session key keeps that id.

`first_token_at` is when the engine generated the answer's first token, visible or not: a
reasoning marker the engine's parser hides (so its chunk carries no text) is still the first
token. A one-token answer of only that marker is `completed` with a first token.

A verifier checks, in order, and reports the first failure: **format** (exact field set and
types; a `completed` receipt has a `finish_reason` and a first token), **signature** (the key id
matches the session key admitted for `attestation_id`, and the signature verifies),
**attestation** (a record exists for `attestation_id` with that session key and verdict `pass`,
admitted before `received_at`, not revoked before `finished_at`, and its stored `report_data`
equals the recomputed [binding](#evidence-binding), binding 2 with the engine the record keeps), **release** (the box and model releases are
on the approved list), **sanity** (`received_at ≤ first_token_at ≤ finished_at`, no negative
counts).

#### Receipt v2

A box that declares `receipt_versions` containing `2` in `hello.declared` may get a `receipt`
object on `request` and `e2e_request`: `{receipt_id, request_id, endpoint}`, plus `req_sha256`
(plain requests: the platform's SHA-256 of the customer's exact body) and `caller` (a checked
caller signature) when present. A box that did not declare it never gets one. For a request with a
`receipt` object the box signs a v2 receipt in `done.receipt` instead of v1:

`v` 2, `kind` `trishool-receipt`, `receipt_id`, `request_id`, `endpoint` (from the context),
`method` `POST`, `status` 200, `outcome`, `finish_reason`, `served_at` (= `times.finished_at`),
`times`, `model` (the served name), `model_release_id`, `weights_manifest_hash` (`sha256:` hex),
`usage` `{prompt_tokens, cached_tokens, completion_tokens}`, `req_sha256`, `resp_sha256`,
`caller` (copied, or null), `served` `{zdr: true, tee, trust, sealed}` (`trust` is
`"hardware"`, or `"operator_attested"` on a [operator-attested box](#operator-attested-boxes)), `box`
`{server_id, box_release_id, attestation_id}`, `session_id` (`sha256:` + attestation_id),
`workload_keyset_digest` (or null), `key_id` (as `session_key_id`), `e2ee`, `toploc_commitment`
(null), `cache` and `signature`: Ed25519 by the session key over the canonical JSON of the receipt
without `signature` (no prefix line).

`served.tee` states only what the box's own last evidence proved: `dstack-` plus the versioned
attestation's `platform.kind` (`dstack-tdx`, `dstack-gcp-tdx`), then `+nvidia-cc` only when that
evidence carries the boot GPU record (`boot_gpu_evidence`). For example a CPU-only bare-metal TDX
box writes `dstack-tdx`, a GPU box on the `dstack-gcp-tdx` platform kind `dstack-gcp-tdx+nvidia-cc`. It never comes from config
or a constant, and GPU count and model are not in it. A TEE box whose evidence names no platform
kind (or that has not proved yet) signs no v2 receipt. Boxes before 12 Dec wrote `tdx+h100-cc`;
checkers read that as TDX plus a GPU claim, which needs a passed GPU proof.

`weights_root`† (Hugging Face releases only; absent for wenc) is the Merkle root (hex) of the
weights the box serves, see [Hugging Face weights](#hugging-face-weights).

`cache` (boxes from 7 Dec; the platform accepts a receipt with or without it) is how the box salted
vLLM's prefix cache, made from the salt actually put on the engine request: `{salted: true, scope:
"account"}` for `trishool.cache_salt` alone, `{salted: true, scope: "account_and_customer"}` when a
sealed request's own `cache_salt` was mixed in, and `{salted: false, scope: "none"}` when no salt
reached the engine. Any other shape is refused by the hub as `format`.

`req_sha256` is the context's for a plain request and, for a sealed one, the SHA-256 of the
plaintext JSON the box opened (after gunzip). `resp_sha256` is SHA-256 over choice 0's answer
text (every `delta.content`, in order), a `\n`, then the canonical JSON of its joined tool calls
(`[]` when none). Reasoning is not covered. `e2ee` is null for a plain request; for a sealed one
`{scheme: "mlkem768-hkdf-sha256-chacha20poly1305-gzip", e2ee_key_id: "mlkem768:" + first 32 hex
of SHA-256(the end-to-end public key that opened it), kem_ct_sha256, request_blob_sha256,
response_key_sha256, response_sealed: true}` (hex SHA-256 of `ct`, of the whole blob, and of the
customer's `e2e_response_pk`). The box removes `trishool_prefix_key` from an opened body before
the engine. `tests/vectors/receipt_v2.json` holds a plain and a sealed v2 receipt.

#### ACI receipt (Phala format, next to v2)

When the `receipt` object also has `aci: true` (a platform that reads it sets it), the box adds
`done.aci_receipt`: the same request in Phala ACI's receipt format (`spec/aci.md` section 7,
github.com/Dstack-TEE/private-ai-gateway), which `@phala/aci-verifier`'s `verifyReceipt` checks.
It is sent only with a v2 receipt and only once the box has a keyset card; otherwise `done` is
as above. Fields: `api_version` `aci/1`, `receipt_id`, `endpoint`, `method` (the v2 receipt's),
`chat_id` (the context's `request_id`, or null), `model` (the request's `model`, or null),
`workload_keyset_digest` (the current card's, as in the customer proof), `served_at` (Unix
seconds, when the box took the request), `event_log`, `key_id` (as v2) and `signature`: hex
Ed25519 by the session key over the canonical JSON without `signature`.

`event_log`, in order: `request.received` `{body_hash: "sha256:" + hex}` (the body the box
processed: a plain request's payload, a sealed request's opened plaintext);
`trishool.gateway_request` `{body_hash, asserted_by: "gateway"}` (plain only, the context's
`req_sha256`; the box can't check it); `trishool.answer` `{answer_sha256}` (v2's `resp_sha256`);
`trishool.box` `{server_id, attestation_id}`; `trishool.receipt_v2` `{receipt_id,
receipt_sha256}` (hex SHA-256 of the signed v2 receipt's canonical JSON). There is no
`response.returned`: the box never sees the bytes the customer receives.

The keyset card stays the same (so does its digest) until the subject or the end-to-end key
changes, or one hour before its `not_after`; a new card lasts 24 hours.
`tests/vectors/aci_receipt.json` holds one; `tests/support/aci_sdk/` checks receipts with the SDK.

### SSH over the line†

Engineers reach a box through the line; the box has no listening port.

- `ssh_open {session_id}` (or `to: "ops"`): the box starts an SSH session on its own SSH server (private
  socket; the host key was sent as `declared.host_key`). The principal is `trishool-ops`.
  `to: "training"` is a training session instead; see
  [Training access](#training-access-box_statetrainingrev2-training_rev-2).
  At most 2 sessions run at once; beyond that the box answers `ssh_close` with reason
  `too_many_sessions`. A repeated `session_id` is ignored. There is no separate engineer user.
- `ssh_data` flows both ways. The box handles the messages of one session in order.
- `ssh_close` ends a session from either side; unknown sessions are ignored. When the line
  drops, every session closes.
- Access needs a certificate from the platform's SSH CA. Everything a session shows is
  recorded and uploaded as `ssh_recording` parts (`part` counts up from 0 per session, `final`
  marks the last; the last part is always sent, even if empty).

A confidential release has no SSH server and refuses `ssh_open` with `ssh_close` reason
`ssh_disabled`. The rules above are for every other release.


## Closing

Too many new connections from one address are turned away before any WebSocket handshake:
an HTTP `429` with `Retry-After` (seconds until the box may try again). A box waits at least
that long before dialling again.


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
| 4429 | `too_many_hellos`, `too_many_failed_keys`, `busy`, `too_many_frames` |

The box closes a line itself only when it is stopping (SIGTERM, which a spot preemption or a
shutdown sends): an `active` box first sends `status` `draining`, so no new answers come, lets
running answers finish for up to 20 s, ends the rest (receipt outcome `interrupted`), then
closes with `1001` and the reason `shutdown`, all within 25 s. It does not redial. The platform
moves its traffic at once instead of waiting for a ping timeout.

This needs the VM's OS to stop the containers before it powers off. A graceful shutdown does
(in dstack: `systemctl poweroff` runs `docker compose stop`). A hard power-off sends no SIGTERM, so
the box can't say goodbye. Examples: a dstack VM `stop`, which kills the VM process, so the host
ends the TCP connection and the hub sees `client_gone`; or a cloud stop that presses the ACPI power
button on an image that doesn't handle it, so the VM is cut later and the hub sees `pong_timeout`.

## Box state and reconcile†

Agreed as vectors before code (10 Dec 2026; the `box_state` object in the vectors). Everything
here is additive and optional during rollout: a box or hub without it works as before. From
stage 1, each side's message table is `messages` with `box_state.messages` laid over it, and
`box_state.valid` / `box_state.invalid` run through the same checks as the main lists.
`box_state.training` (`key_rotated`) is for the training stage, not stage 1.

**Generation.** The platform keeps a desired generation per box, `target_gen`, and raises it
only when it wants something different (a new release, a roll back, a `clean`). The box keeps
the gen of the job it is running, else of its last job; after an agent restart it starts at 0
and never reloads a saved one. A re-sent order reuses its `target_gen` (a new `order_id` is
fine).

- `load_model`, `restart_engine` and `clean` carry `args.target_gen` (int ≥ 0; required and
  ≥ 1 on `clean`). Absent on `load_model` / `restart_engine`: a legacy order, run as today, the
  box's gen unchanged.
- **Only to a box that says it understands it.** A box declares `box_state` in `hello.declared`
  (optional int ≥ 1, a **level**: the box declares the highest level it supports). `1` = it
  understands `target_gen`, `clean` and the new status fields; `2` = also `clean` with `reset`
  (staff "Empty this box", rev 16). The platform sends `target_gen` and `clean` only to a box at
  ≥ 1 (an older box's order args are strict and it would refuse the order), and `clean` with
  `reset` only to a box at ≥ 2: a box below 2 is refused up front, never drained, and a reset the
  hub cannot send answers `order_unsendable`. A receiver treats an unknown higher level as at
  least what it knows, and a value below 1 (or no field) as no box state. The hub keeps the
  level per line (its own send check) and passes it to the platform with the box's admission;
  the platform keeps it beside the box's report (the level of its latest admission).
- The box decides by `box_state.gen_decisions`: higher → new job (`busy` while another model job
  runs); same while that job runs → `status` repeating the current step and `order_result`
  `ok: false`, code `in_progress` (the job's own result follows when it ends, for the order that
  started it); same after it ended → `status` and the job's result at once (`ok` when in sync);
  lower → nothing, `status`, `order_result` code `stale` (the platform alerts on `stale`, never
  retries). Content is the truth: the same gen after the job ended (`ok` or failed) reports `ok` at once
  when the content matches, and otherwise runs the job again under the same gen, resuming what
  is on disk. Every recovery re-sends the same gen; loops are stopped by the platform's rate
  limit (5 → 10 → 20 min, stop after 3), never by the box refusing. Only a declare (a new release
  or a staff retry) raises the gen. After a restart (gen 0) a higher gen
  whose content already matches is an adopt: the box re-hashes the files on disk and takes the
  running engine over (no download, no engine restart), then `ok`. The box binds its gen to the `server_id` it was admitted as; admitted under another
  `server_id`, its gen goes back to 0.
- **Steps.** New sub-states travel in `status.step` (`box_state.steps`, with the heartbeat word
  each maps to). The heartbeat `step` keeps its closed set until the hub accepts new words.
  `checking_disk` replaces `checking`; the platform accepts both during rollout.
- **Start-up sweep** (box only): a `.partial` (and its `.partial.json`) under `models/` is deleted
  only when no download runs and it was last written more than 24 hours ago.

**Status fields** (all optional; a box that sends one sends all four after `admitted`):

| Field | Type | Meaning |
|---|---|---|
| `observed_gen` | int | the box's gen as above; 0 after an agent restart |
| `serving_release` | str | the model folder name the engine serves, read from the engine (`state.json` + `/v1/models`), never from memory; `""` when nothing serves |
| `inventory` | object | `{folders: {name: int}, partials: [{name: str, bytes: int, active: bool}], free_bytes: int}`, strict |
| `proof_kind` | str | `nras` (TEE) or `self_report` (operator-attested) |
| `engine_digest` | str | the running engine container's image digest, `sha256:<64 lowercase hex>`, as the launcher reads it; `""` when no engine runs (training, an emptied box) or the box has no launcher. Sent in every status (15 Dec 2026). A self-report between proofs: what a box is trusted to run is decided by its attested binding-2 evidence |

Folder names follow the `disk_models` rule (`box_state.model_folder_pattern`), at most 64.
A partial's `name` is its path under `models/`, plain segments, no `.` or `..`, ending
`.partial`, at most 256 entries; `active` says a download is writing it. `observed_gen` and
`serving_release` go in every `status`; `inventory` after `admitted` and on every `starting`
step change, never on byte ticks (bytes stay in `detail`). Heartbeat `disk_models` stays as it
is. The hub keeps only `observed_gen` and `serving_release` in its live box record, never
`inventory`.

**Replace loads name what they give up.** A `load_model` with `disk: replace` to a box that
declared `box_state` carries `gives_up` (a model folder name): the release the replace deletes.
When something serves and it is neither `gives_up` nor the new release's own folder, the box
deletes nothing, keeps serving and answers `order_result` `gives_up_mismatch` (`ok: false`) with a
`status` carrying its `serving_release`. That is a load-class answer, never a trust failure: the
platform re-sends the same load (same `target_gen`, new `order_id`) with `gives_up` set to the
`serving_release` the box reported. The box sends that `status` **before** the
`gives_up_mismatch` answer, so the re-send names what it really serves; a `gives_up_mismatch`
from a box that never reported a `serving_release` is not re-sent (the load fails, load class).
After a failed replace nothing serves, so a retry is never refused. The platform sends it only when that release is not one it keeps, or staff approved
giving it up.

An order whose args break their shape is answered `refused` by the box; the hub never sends
one (its outgoing check drops it).

**`clean`** (platform, control key): `args {target_gen: int ≥ 1, keep: [model folder names]}`,
nothing else. The box deletes every folder under `models/` not in `keep` (with the delete steps
and checks of [Making room on the disk](#making-room-on-the-disk)), then sends `status` with
`inventory`. It never deletes the folder its engine serves (`refused`, nothing deleted, when
`keep` leaves it out), never anything outside `models/`, and answers `busy` while a model job
runs. Answers: `ok`, `busy`, `refused`, `stale`, `in_progress` (the same gen re-sent while it
deletes) and `engine_error` (a folder survives its delete: status step `delete_verify_failed`,
`error_code` `folder_still_there` first). Cases: `box_state.clean_cases`. The
platform's `keep` always holds its target release and every kept release, so a `clean` never
races the download it ordered. **Full reset** (`reset: true`, operator 10 Dec): only the staff action "Empty this box", after its
approval, ever sends it, and only to a box that declared `box_state` ≥ 2 (rev 16); no reconcile or auto-fix rule may. Args `{target_gen, keep: [], reset:
true, then: "empty"}` exactly (`reset` without `then`, a non-empty `keep`, `reset: false` or
another `then` are refused). The platform drains the box first (`drain`). The box stops its
engine (`unloading_old_model`), deletes every model folder (`deleting_old_model`,
`old_model_deleted`, `delete_verified`), then sends `status` `hardware_verified` / `idle` with
`serving_release` `""` and an empty inventory, and answers `ok` (`busy` while a model job runs).
The box stays Unassigned until the platform gives it a model by the normal path. Without
`reset`, `clean` deletes only non-serving folders.

**Steps and GPU faults (rev 12, operator 10 Dec).**
- A plain drain (no switch) reports `status.step` `draining` (heartbeat word `finishing_requests`); a
  switch keeps `switching_model`.
- The heartbeat word `loading` is retired. `weights_verified` and `weights_reused` map to `verifying`;
  `engine_starting`, `engine_adopted`, `engine_settings` and `engine_restart` map to `engine_starting`.
  Hubs accept `loading`, `verifying` and `engine_starting` during the rollout; a rev 12 box never
  sends `loading`.
- `heartbeat.gpu_fault_xid?` (int ≥ 0) and `hello.declared.gpu_fault_xid?` (int ≥ 0): the **first**
  severe XID (§12a list: 48, 63, 64, 74, 79, 92, 94, 95, 119, 120) latched since this boot, 0 for
  none. It never changes within a boot; only a new boot clears it. At join the box states its latch
  or, without one, what the since-boot kernel log shows; it leaves the field **out** when it cannot
  tell, and the platform then admits it as today (the GPU proof is the real check). The platform
  refuses a join whose value is not 0 (`gpu_fault_since_boot`, trust class).
- After a confirmed GPU fault the box refuses `load_model`, `restart_engine` and `clean` without
  `reset` with `order_result` `gpu_fault` (deletes nothing) and reports `status` `failed`
  `gpu_broken` / `gpu_gone`. Its own watchdog may reboot it at most once an hour; the platform never
  orders a reload, return or restart for it.

**Progress for every step (rev 14, operator 10 Dec; `box_state.progress`; names from the box
owner).** The platform compares values, not arrivals (the agent's 30 s ticker re-sends the latest
values even when nothing moved).
- `status.job_gen?` (int ≥ 0, top level, strict): the target_gen of the model job running now, on
  every status while a job runs, left out when none does.
- `status.detail` keys while `starting` (read loosely: a key of the wrong shape is dropped, never a
  refused frame; at most one status per 30 s per step plus the ticker, a phase change at once):
  - `bytes_hashed` / `bytes_to_hash`, `files_hashed` / `files_to_hash`: a hash pass in
    `checking_disk`, the adopt re-hash, or `verifying` where one exists; after each file and at least
    every 1 GB. Separate from `bytes_done`, so download and re-hash never mix.
  - `gpu_mem_loaded_bytes` (whole-box NVML memory used now minus at the start of the engine start,
    floor 0) and `gpu_mem_total_bytes`, while `engine_starting`.
  - `engine_phase` (`process_started`, `loading_weights`, `weights_loaded`, `compiling`,
    `capturing_graphs`, `kv_cache_ready`, `api_up`; an unknown name is kept as unknown, never refused)
    with `engine_phase_done` / `engine_phase_total` where the engine prints a counter.
  - `idle_s`: seconds since the last sign of life of the starting engine (N5, log-only: the box does
    not fail on it yet).
- Heartbeat, once per beat: `bytes_hashed` / `bytes_to_hash` while the step is `checking_files`,
  `gpu_mem_loaded_bytes` and `engine_phase` while `engine_starting`.
- **N5** later: the box fails a start `engine_start_stalled` (load class; the row exists now) only
  when no sign of life changed for 10 minutes, never during `compiling`, NCCL / Ray start-up, memory
  profiling or an unknown phase.
- **Unknown is shown by leaving a field out**, never by a sentinel: every wire integer is ≥ 0 (a
  `-1` is refused). A box that cannot read its GPU fault latch leaves `gpu_fault_xid` out.
- An absent signal means no progress information: the platform uses only the computed outer limit,
  and passing it gives one alert, never an order.

**Engine crash report (rev 15, operator 10 Dec: no engine log at all; `box_state.crash`).** A
`failed` / `engine_crash` status carries `detail.crash` and nothing else about the engine.
- New `reason` codes (all sub-causes of `engine_crash`, class load): `cuda_error`, `nccl_error`,
  `weights_corrupt`, `unsupported_gpu_arch`, `model_config_invalid`, `port_in_use`,
  `engine_killed`; the earlier codes stay (`unknown` = no known cause).
- New optional `phase` (the rev 14 engine phase reached; `api_up` = it crashed while serving) and
  numbers `shards_loaded`, `shards_total`, `gpu_mem_used_mib`.
- The report is also sent for a crash **after** the engine was ready, with `phase` `api_up`.
- **Privacy:** the box never keeps, logs or sends engine text, only a code and numbers from the
  fixed lists. After the engine is ready it matches only fixed crash markers (out of memory, CUDA,
  NCCL) and otherwise uses the exit code, the signal and memory facts; no other line is read for
  anything else, kept or forwarded. A crash of any other shape is dropped and the status kept.
- A `cuda_error` with a §12a XID is a GPU fault: the hardware path wins.
- **Engine restarted after a crash** (operator 10 Dec): when the engine crashes while serving and
  the engine supervisor's own automatic restart brings it back (ready again), the box sends one
  `status` per such restart: `state` `active`, `step` `engine_restarted`, `error_code` `""` (not a
  failure), `detail.crash` = the report of the crash it came back from (`phase` `api_up`; codes and
  numbers only), `detail.restart_id` (string matching `^[0-9a-f:]{1,40}$`, "<engine start
  generation>:<supervisor run id>", always sent by a rev 15 box) and, optionally,
  `detail.restarts` (int ≥ 1). A written frame is not a delivered one, so the box **re-sends** its
  last `engine_restarted` once after every `admitted` while it is still `active` and that restart
  is still on record (as it re-sends its last failure code). The platform counts **distinct**
  (server, `restart_id`, `restarts`) and drops repeats: no second bell, not counted twice. The
  agent's own heal after an engine exit is a separate, unchanged
  path (`engine_crash` → heal → `engine_ready`, or `engine_heal_gave_up`). The platform raises a
  staff line "engine restarted after a crash: <label>" with the next step and keeps its own
  per-box count of distinct restarts over 24 hours (the count the caps read).

**Platform side.** Reconcile compares each status/heartbeat with the desired state by
`box_state.in_sync`: in sync when `observed_gen == target_gen`, `serving_release ==
target_release` and every kept release is on disk or downloading under this gen. A box without
the fields is `unknown`, never a mismatch.

**Failure causes** (fail closed): `box_state.failure_causes`, one row per code with its class.
Only `load` may come back as itself; a code with no row counts as `trust`. Each side has a test
that every code it can emit has a row. The platform with the table ships before any box image
that emits a new code; a box adds its code here (both repos) before it may send it. An
`order_result` `stale` is an alert for the platform (the box is ahead of it), never a retry.

**`key_rotated`** (box, training stage only): `new_box_key: str`, `target_gen: int`,
`old_box_key_sig: str`. The envelope is signed by the session key; `old_box_key_sig` is the old
box key's signature over the canonical statement `{purpose: "trishool.box_key.rotated.v1",
old_box_key, new_box_key, session_key, target_gen}`. The hub refuses it until then.

### Training (`box_state.training.rev1`, training_rev 1)

Design §4a/§4b. Its own revision counter (`training_rev`), so it never clashes with the box state
revisions. Vectors: `box_state.training.rev1.valid` / `.invalid`; `key_rotated` frames in
`box_state.training.valid` / `.invalid`. Built by the training chat (separate PRs, after the demo).

> **Read with training_rev 2.** The `training` order, its steps (`claim`, `open`, `close`, `end`),
> its codes and the declared flag below still hold. What rev 2
> ([Training access](#training-access-box_statetrainingrev2-training_rev-2)) replaces: training
> users reach OpenSSH in the training container through the door, checked against
> `training_keys`, not `trishool-train` certificates; and there is no box-key swap and no reboot
> after a job, so `key_rotated`, the `reboot` step and automatic re-approval are not built.
>
> **Staff order (15 Dec).** The launcher alone starts and stops the training container, on
> admin-signed orders (Launcher order relay), so a job runs in this order: `claim` (the box takes
> it whatever the launcher says, and reports `claimed`), the launcher's `training_open` (the box
> reports `training_open`), `open` (needs the launcher open: otherwise `training_unavailable`, and
> the job stays where it was), `close`, the launcher's `training_close`, then `end` (`in_progress`
> until the launcher has closed training). An agent restart forgets the job but not the launcher's
> state: on the box's rejoin the platform binds the job to the new session key and sends the job's
> current step again, then its allow-list; a box with no job in memory takes that step as its own.

- **Declared:** `hello.declared.training: 1` (optional int). Only an operator-attested box with the
  training container declares it. The platform claims only such boxes; the hub sends the
  `training` order only to them.
- **Never automatic:** only a staff action, or the platform carrying out a staff-approved end time
  (`close` then `end`) or acknowledging a recorded hand-over (`reboot`), sends `training`; no
  reconcile or auto-fix rule ever does.
- **TEE boxes:** the platform refuses a claim up front (not operator-attested, or no
  `declared.training`), and a TEE box that still receives one answers `training_unavailable`, until
  P2 (SSH on TEE) passes.
- **Order `training`:** `args` exactly `{target_gen: int >= 1, step: "claim" | "open" | "close" |
  "end" | "reboot"}`; anything else is `bad_field`. Answers `ok`, `refused` (no training container,
  step out of order), `stale` (lower gen), `in_progress`, `busy`, and `training_network_open`,
  `training_unavailable`, `key_rotation_failed`, `training_wipe_failed`; a same-gen re-send of a
  step already done is answered at once, an `end` whose wipe failed with `training_wipe_failed`
  again. The launcher keeps a failed wipe (its `/state`: `wipe_failed`, `{job_id, scratch_files}`
  or `null`; `job_id` is `""` after a hand-signed close) across launcher and agent restarts. Every
  `end` answers `training_wipe_failed` until a later training close or `training_wipe` succeeds; the staff
  full reset does not touch training scratch, so it does not clear it. A close that broke while
  users may still be inside leaves training open and the engine stopped: `end` answers
  `training_wipe_failed`, `training_wipe` is refused (`training_open_now`), and a new
  `training_close` is what tries again.
  - `claim` → status `state: "training"`, steps `claimed` → `emptying` → `empty` (engine stopped,
    every model folder deleted, as the staff full reset does; `inventory` empty).
  - `open` (after `empty`) → `access_open`: SSH certificates with principal **`trishool-train`** land
    in the training container (non-root, no Docker socket, no data folder, GPUs + scratch only);
    `in_use` while one is connected. `trishool-ops` is unchanged.
  - `close` → `access_closed`: every training session closed, new ones refused.
  - `end` (implies `close`) → `wiping`: sessions closed, the **agent** makes the new box key and
    sends `key_rotated`, answers `ok`, and stays in `wiping` **without rebooting** (scratch is
    memory in the training container; the job's reboot clears it).
  - `reboot` (only from `wiping` after a recorded `key_rotated`): the platform's signed
    acknowledgement. The box writes its acknowledgement marker and reboots; it swaps in the new key
    only after a real reboot (a different boot id) with that marker present. Without it, the next key
    is deleted at start and the box keeps the old key (the platform sends it to a person). Elsewhere
    `refused`; `key_rotation_failed` if the next key is gone. An agent restart during a training job
    keeps the job open: model orders and claims are refused until it ends with a reboot.
- **`key_rotated`** (box): `new_box_key: str` (Ed25519 key text), `target_gen: int >= 1`,
  `old_box_key_sig: str` (64 bytes), nothing else; it joins each side's message table **with the
  training build** (an overlay in `box_state.training.messages`; until then the hub refuses it). The
  hub checks the envelope (session key) and passes it to the platform with the line's session key.
  The platform checks `old_box_key_sig` against the box key the server was admitted with and that
  session key, and records it only for its open training claim with that `target_gen` and the
  session key it saw at the claim; anything else is refused (`key_rotation_refused`) and told to a
  person.
- **Automatic re-approval** (platform setting `auto_approve_ordered_key_rotation`, **off** until P1
  passes): the join with the new key is approved without a person only when every check in
  `auto_approval_checks` holds; any failure keeps the new key pending for a person, with the failed
  check named.
- **Codes** (`box_state.training.rev1.failure_causes_rows`, all `trust`): `training_unavailable`,
  `training_wipe_failed`, `key_rotation_failed`, `training_network_open` (box),
  `key_rotation_refused` (platform). They join
  the platform's `failure_causes` table with the training build's own migration.
  - `training_network_open` (redefined 15 Dec, when training gained an outbound network): the
    training container has a way out other than `training_egress`, `training_egress` is shared
    with the agent, engine or launcher, or training can reach cloud metadata or the host. The
    compose lint refuses the first two at release time with this code in its message, so a
    released compose never has them; the third is the host firewall's to close. A box emits the
    code only if it detects one of these at run time.

### Training access (`box_state.training.rev2`, training_rev 2)

Added 14 Dec 2026.
Our own team reaches a non-TEE box's training container with plain `ssh`, through an SSH door in
the hub, over this line. The box passes the sealed SSH bytes to an OpenSSH server inside the
training container; it never opens them. Two locks: the door checks the person's key against live
grants, and the training sshd checks it against the allow-list the platform sends here. Vectors:
the `tr2_*` and `contract_*` frames in `valid` / `invalid`, and `box_state.training.rev2` (test SSH
keys, a host certificate, and the box's rules as `cases`).

- **Declared:** `hello.declared.training: 2`. The door sends `ssh_open {to: "training"}`,
  `training_keys` and `training_host_cert` only to a box that declared 2 or more. A box that
  declared less gets no training sessions.
- **`ssh_open.to`** (optional): `"ops"` (the default when absent: the engineer session, unchanged)
  or `"training"`. Any other value is `bad_field`.
- **`training_keys`** (platform, control key): the whole allow-list for the box's training job, as
  it is now. Sent on every change and on every (re)join while a job is live, before any session.
  - `keys` maps each key's fingerprint to `{key, person}`, nothing else, at most 64 entries; `{}`
    means nobody. The fingerprint is OpenSSH's: `SHA256:` and the unpadded standard base64 of
    the SHA-256 of the key's binary form (43 characters), and it must be the fingerprint of
    `key`. `key` is exactly `<type> <standard base64>` (no options, no comment, at most 2 048
    characters); the type is `ssh-ed25519`, `ecdsa-sha2-nistp256` or `ssh-rsa` and equals the
    type named inside the binary form. `person` is the staff member's id
    (`[A-Za-z0-9_-]`, 1 to 64 characters). Anything else in a key entry is `bad_field` (field
    `keys`).
  - `to` binds the list to one box, like an order's `to`: a list sent to one box is no use to
    another, nor to the same box after its agent restarts (a new session key).
- **`training_host_key`** (box, session key): the public half of the host key the box made for
  this job's training sshd (`ssh-ed25519 <standard base64>`, no comment), for `target_gen`. A
  fresh one for every job.
- **`training_host_cert`** (platform, control key): the host certificate the platform made for
  that key: `ssh-ed25519-cert-v01@openssh.com <standard base64>`, at most 8 192 characters,
  principal `trishool-<box name>`, valid until the job's end + 1 h. The laptop checks it against
  one `@cert-authority` line. The hub checks only its shape; the box checks the rest (below).
- **The box's rules** (`box_state.training.rev2.cases`). Each applies only to a well-formed frame
  with a good signature; a frame that fails either is dropped as usual. "Ignored" means logged
  and dropped without an answer.
  - `training_keys` is ignored when `to` is not the box's session key (`not_this_box`), when no
    training job is open (`no_training_job`), when its `target_gen` is not the job's
    (`other_target_gen`), or when its `list_seq` is not higher than the last one the box accepted
    for that `target_gen` (`old_list_seq`; a re-send of the same list is ignored too). Otherwise
    it replaces the list as a whole. A new job starts with no list.
  - `ssh_open {to: "training"}` is answered `ssh_close` with reason `training_closed` unless the
    job is `access_open` or `in_use`, and with `no_access_list` unless a `training_keys` for the
    job's `target_gen` has been accepted. A confidential release still answers `ssh_disabled`
    first. `ops` sessions are unchanged.
  - `training_host_cert` is ignored when `to` is not the box's session key, when no job is open,
    when its `target_gen` is not the job's, when the box sent no host key for that `target_gen`
    (`no_host_key`), when it is not a host certificate (`not_a_host_cert`), or when the key it
    certifies is not the host key the box sent (`cert_key_mismatch`).

### Training flow control (`box_state.training.rev3`, training_rev 3)

Added 15 Dec 2026. A training session's bytes from the box to
the laptop now move only as fast as the laptop takes them. Before this, a laptop reading slower
than the box sent (a big `scp` over a slow link) filled the hub's buffer for the session, and the
hub closed it with reason `limit`. Everything in training_rev 2 is unchanged. Vectors: the `tr3_*`
and `contract_ssh_window_*` frames in `valid` / `invalid`, and `box_state.training.rev3` (the
numbers and the box's sending rule as `cases`).

- **Declared:** `hello.declared.training: 3`. The hub sends `ssh_window` only to a box that
  declared 3 or more, and only for `to: "training"` sessions. A box that declared 2 still gets
  training sessions, with no window: the hub's cap alone protects the line.
- **The credit:** each training session starts with 4 194 304 bytes (4 MiB) of credit, counted in
  data bytes (decoded), box to platform only. Each `ssh_window {session_id, bytes}` adds `bytes`
  (1 to 67 108 864). The box sends `ssh_data` for the session only while the bytes it has sent
  stay within the credit, and holds the rest (reading less from the training sshd) until more
  credit comes. `ssh_window` for an unknown session or an `ops` session is ignored.
- **The hub:** it grants credit as the person's laptop takes the bytes, so a box that keeps the
  rule never has more than 4 MiB waiting at the hub. It still closes a session with reason
  `limit` if more than 8 MiB ever wait (the hard stop, unchanged).
- **The other way** (laptop to box) needs no window: the hub sends a session's bytes only as fast
  as the line carries them, and SSH's own window slows the laptop.

### Launcher order relay (`box_state.launcher_order`)

Added 15 Dec 2026. A v1 box's launcher starts and stops the training
container, and swaps or restarts the engine, only on an order an admin signed with one of the
launcher order keys pinned in the box's compose (a comma-separated list, so more than one admin
can sign and a new key is a new release). Until now that order reached the launcher only through
`docker exec` into the agent, which only the miner can run. This relay carries it over the line.
Vectors: `box_state.launcher_order` (its order frames in `valid` / `invalid`, a test admin key
and the two orders those frames carry).

- **The order:** `launcher_order {order}`, a control-signed `order` like any other (60 s life,
  `to` the box's session key). `order` is the launcher order's JSON text exactly as the admin's
  `launcher.tool sign` printed it, 1 to 8192 characters. No other arg (`bad_field`).
- **Nobody between signs or changes it.** The platform relays the text staff pasted after an
  approval; the hub signs only the `order` envelope; the box POSTs the text's UTF-8 bytes to the
  launcher's `/order` as they are, without parsing or re-encoding them. The launcher checks the
  admin signature, its own id (`to`), freshness and `seq` exactly as for an order sent by hand, so
  a forged, altered, stale or replayed order is refused by the launcher, never by the relay.
- **The answer:** `order_result.code` is `ok` when the launcher accepted the order (it runs it in
  the background and reports the outcome through its events, which the box sends as status steps:
  `training_open`, `training_closed`, …); `launcher_<code>` when the launcher refused it with
  `<code>` (`bad_signature`, `not_this_launcher`, `expired`, `bad_order`, `replay`, `busy`,
  `training_open`, `training_not_open`); `launcher_error` for any other answer; and
  `launcher_unavailable` when the box has no launcher or it did not answer. A box from before this
  relay answers `refused` (an unknown action).

### Launcher orders, version 2

Added 24 Dec 2026. `launcher_order` also carries a second kind of order: an admin approves with a
passkey, and the platform signs the order itself when it sends it. The launcher obeys only when it
sees both. The relay is unchanged. Hand-signed orders (above) keep working as they are.
Vectors: `tests/vectors/launcher_order_v2.json`, written by the script beside it.

- **Which keys:** the box's compose pins one root key (`TRISHOOL_LAUNCHER_ROOT_PUBKEY`) and the
  platform's order keys (`TRISHOOL_LAUNCHER_PLATFORM_PUBKEY`, comma-separated), all Ed25519. A
  launcher missing either refuses every version 2 order (`v2_not_configured`).
- **The order:** `{v: 2, order, sig, permit?}`. `sig` is the platform's signature over `order`'s
  canonical bytes. `order` has `kind`, `seq`, `to` and `expires_at` as a hand-signed order has,
  with one `seq` shared by both kinds, plus:

| `kind` | More fields | Permit |
|---|---|---|
| `training_open` | `job_id`, `permit_hash` | `training_permit` |
| `training_close` | `job_id`, `final` (bool), and with `final: true` also `permit_issued_at` (unix ms) | none |
| `training_wipe` | none | none |
| `engine_release` | `release_id`, `image`, `permit_hash`, `ready_timeout_s?` | `engine_permit`, `action: release` |
| `engine_restart` | `permit_hash` | `engine_permit`, `action: restart` |
| `admin_list`, `engine_list` | `list` | none: the list carries its own signature |

- **The permit:** `{body, webauthn}`. `body` names the box (`to`), the job (`job_id`, `owner`) or
  the engine change (`action`, `release_id`, `image`), the admin (`admin_id`, `list_version`) and
  its life (`issued_at` to `not_after`: at most 7 days for training, 60 minutes for an engine).
  It is accepted from 120 000 ms before `issued_at`, so a box whose clock runs a little behind
  does not refuse a new permit; `not_after` has no allowance.
  `permit_hash` is the SHA-256 (hex) of its canonical bytes; the same 32 bytes are the passkey's
  challenge. `webauthn` is the ES256 assertion: `authenticator_data`, `client_data_json`,
  `signature` (DER), each base64url with no padding. User presence and verification are required.
  Client data with `crossOrigin: true` (signed inside another site's page) is `permit_bad_origin`.
- **Once or many times:** a training permit opens its job as often as needed while it lives. A
  `training_close` with `final: true` ends the job for good (`job_ended` afterwards), and is
  accepted even when training is not open. Its `permit_issued_at` is the `issued_at` of that job's
  permit. The box keeps the last 64 ended job ids and the highest `permit_issued_at` it has seen; a
  `training_open` whose permit was issued at or before that time is `job_ended` too. So the
  permit for a new job must be issued after the last job on the box ended.
  An engine permit is obeyed once (`permit_used`).
- **Wiping again:** `training_wipe` (version 2 only) empties the training scratch as a close does,
  for a box whose wipe failed. It is taken only while training is not open (`training_open_now`),
  whether or not the box holds a failure, and leaves the engine alone. `ok` means only that the
  order was taken. The result is a status with step `training_closed` in the box's current state:
  `error_code` `training_wipe_failed` when files may remain, else clean. Its usual status follows.
  While the box holds a failure, no status names step `training_closed` without that code, the
  engine's start after a close included. A box from before `training_wipe` has no such rule: only
  a clean status after an accepted `training_wipe` proves a clean wipe.
  A box in state `failed` says a clean result with its own `error_code`, and a failed one only
  once it has left that state. A wipe that broke or was cut off by a restart is a
  failed one too, with `scratch_files` `-1` (not known). Deleting a large scratch may take up to 30
  minutes, and the launcher answers `busy` meanwhile. No result after that: the agent restarted
  meanwhile; send the order again.
- **Refusals:** as above, plus `v2_not_configured`, `permit_mismatch`, `permit_expired`,
  `admin_list_behind`, `admin_unknown`, `permit_bad_challenge`, `permit_bad_origin`,
  `permit_bad_rp`, `permit_no_user_check`, `permit_bad_signature`, `job_ended`, `permit_used`,
  `training_open_now`.
  They reach the platform as `launcher_<code>`.
- **The admin list** `{kind, version, prev_hash, admins, signed_by}` names the admins whose
  passkeys count (at most 16), each `{id, name, alg: "ES256", public_key, rp_id, origins}`.
  `signed_by` is `{root}` (the root key's signature over the list without `signed_by`) or
  `{admin_id, webauthn}` (a passkey assertion over the same bytes by an admin on the list the box
  holds). The root signs version 1 and may skip versions; an admin's list is exactly one version
  up, names the held list by `prev_hash` and keeps at least 2 admins. `prev_hash` is the SHA-256
  (hex) of the list before without `signed_by`, 64 zeros in version 1; on a list the root signed
  only its form is checked.
- **The engine list** `{kind, version, engines: [{release_id, image}], sig}` (at most 64) is signed
  by the root alone. On a box that pins a root key, an `engine_release` of an image that is not on
  it is refused, **hand-signed or not**.
- **List refusals:** `engine_not_listed`, `engine_list_missing`, `admin_list_bad_signature`,
  `admin_list_bad_version`, `admin_list_bad_prev_hash`, `admin_list_too_small`,
  `engine_list_bad_signature`, `engine_list_bad_version`.
- **New root key:** a launcher whose compose pins another root key drops both lists and waits for
  new ones.

### Launcher view in status (`box_state.launcher_view`)

Added 15 Dec 2026. A signed launcher order names the launcher it is for (`to`, the
launcher's id, made at random the first time it starts) and carries a `seq` above the last one it
accepted. Neither was visible outside the box, so on a sealed box (no shell) staff could not build
an order. The box now says both.

- **Where:** `status.detail.launcher`, an object `{id, seq, phase}` (and, from 24 Dec 2026,
  `admin_list_version` and `engine_list_version`), on every status of a box with
  a launcher, from its first look at the launcher on. A box without a launcher (or before its
  first look) leaves the key out. No new message field: `detail` is already a free object, so a
  platform from before this section accepts it unchanged.
  - `id` (string): the launcher's id, the `to` of an order for it, e.g. `launcher-1a2b3c4d5e6f7a8b`.
  - `seq` (int >= 0): the last order seq the launcher accepted; a new order must carry a larger one.
  - `phase` (string): what the launcher is doing: `idle`, or the order it is running.
  - `admin_list_version`, `engine_list_version` (int >= 0): the lists it holds, 0 for none. The
    platform sends a missing list before an order that needs it. A hub that takes exactly three
    fields must take these before boxes that send them join.
- **When:** with every status the box sends anyway (after joining, after each step), and at once
  in a status of its own when any of them changes (an accepted order, a phase change, a new
  launcher after a reset). That status repeats the box's current `state`, `step` and `error_code`
  unchanged.
- **Trust:** the values are the box's report of its own launcher, for addressing orders only. The
  launcher still checks the admin signature, `to`, freshness and `seq` itself, so a wrong or stale
  value only gets an order refused (`launcher_not_this_launcher`, `launcher_replay`), never run.
- **Platform:** keep the latest `detail.launcher` per box (a newer status replaces it) and show
  `id` and `seq + 1` where staff build a launcher order.

### Lease end in status

Added 24 Dec 2026. `status.detail.deletes_at` (int, unix ms), in every status of a leased test box
that knows when its lease deletes it; absent on every other box. The platform refuses a training
job that would end after it. A box's own report, for planning only.

## Changes from the tested draft

The vectors of the tested draft are unchanged and every one of them still passes. What the
platform has to implement on top of the draft:

**New message types** (strict bodies as in the table above)

1. `status` (box, session key): `state`, `step`, `error_code` strings and a `detail` object.
2. `weights_key` (platform, control key): `model_release_id`, `epk`, `nonce`, `ct`. Sent after
   accepting the evidence of a `load_model` order.
3. `ssh_open` (platform, line key): `session_id`.
4. `ssh_data` (both ways; session key from the box, line key from the platform): `session_id`,
   `data`.
5. `ssh_close` (both ways, same keys): `session_id`, `reason`.
6. `ssh_recording` (box, session key): `session_id`, `part`, `final`, `data`.
7. `cache_report` (box, session key): `held` and `dropped`, lists of fingerprints. Absent when
   the release has cache events off.
8. `keys` (box, session key): `e2e_key` and `not_after`, after the end-to-end key is replaced.
   On an encrypted line the message is sealed like any other box message.
9. `attest` (platform, line key): `nonce`. On an encrypted line the signature is empty and is
   not checked.
10. `attest_result` (box, session key): the three raw dstack bodies and `keyset_digest`, or
    `error` alone (`bad_nonce`, `busy`). This is not a `failed.code`.
11. `e2e_request` (platform, line key): `request_id`, `blob`, `headers`, `trishool`. On an
    encrypted line the signature is empty and is not checked. The hub copies the blob layout
    and the HKDF labels in [Sealed requests](#sealed-requests).

**Shapes of the draft's free-form objects**: `hello.declared`, `evidence.evidence`,
`done.receipt`, `order.args` (per action), and the `trishool` key in `request.payload`, all
above. `status.detail` is new with `status`.

**New order actions' arguments**: the draft names the four actions; `args` is now defined for
each (`drain`, `restart_engine`, `recheck`, `load_model`). `load_model` carries the manifest,
its signature and the nonce for its proof; the platform sends the data key afterwards in
`weights_key`. `order_result` for `load_model` comes when loading is over, not when the order
is accepted, and the box answers `busy` to a second `load_model` or `restart_engine` while one
runs.

**Evidence binding**: the draft says "a proof binding nonce and session key". It is now
defined: `report_data` = SHA-256 over the nonce, the 32-byte session key and the release id (or
`none`), copied into the TDX report data and the GPU nonce. `evidence.model_release_id` says
which release it names. The platform must recompute it.

**Changed or added rules**

- `attestation_id` is the admission `report_data` (hex). The platform stores the nonce and
  release with it; receipts name it. A same-session reconnect keeps it.
- A permanent refusal (close `4401`, a key, miner or server gone for good, or an image the
  platform does not accept) makes the box stop redialling at once; it re-checks with a normal
  join after 15 minutes doubling to 1 hour, and its watchdog neither restarts nor reboots it
  meanwhile ([Reconnecting](#reconnecting)). A lighter pre-join check would need a protocol
  addition (for example, `hello` declaring the image's compose hash, app id and OS image so the
  platform can refuse those before the `challenge`). Any other refusal is redialled after 30 s doubling to at
  most 15 minutes ([Reconnecting](#reconnecting)). A reboot is only for a local fault
  or the 4-hour safety net. Draft: "not retried in a loop".
- `failed` replaces any "box error" message for a request: `overloaded` when the box is not
  serving or is draining, `engine_error` for a payload that is not a chat request,
  `context_too_long` as in the draft, `invalid_input` only for a broken customer image, and
  `invalid_request` for any other engine 4xx before the answer starts. The platform does not
  retry `invalid_input`, `invalid_request` or `context_too_long`, and none is counted against
  the box. The box only sends the code. `policy_refused` stays a known code and the box
  does not send it. An answer that is cut off by `drain` ends with `done` and a receipt whose
  outcome is `interrupted`, not with `failed`. `e2e_replay`, `e2e_model_mismatch`,
  `e2e_header_mismatch`, `e2e_open_failed`, and `e2e_not_confidential` are the same kind of code:
  the platform does not retry them and does not count them against the box. The box only sends
  the code.
- `trishool` holds only `client_nonce`, `cache_salt`, and optional `prefix`. There is no tier
  and no per-tier system message. Customer payload fields are forwarded except the denylist in
  [Request payload](#request-payload).
- The GPU proof is dstack's boot record (`boot_gpu_evidence`), never AttestGpu evidence. The box
  does not send `evidence_hex` or `gpu_raw`. A customer may ask for fresh AttestGpu evidence on
  top ([Fresh GPU evidence on request](#fresh-gpu-evidence-on-request)).
- SSH allows 2 sessions. The principal is `trishool-ops`.
- A receipt's `worker_id` is that box's `server_id`.
- If the engine exits while the box is `active`, `status` reports state `failed` and
  `error_code` `engine_crash` within 30 s; if it stays alive but stuck, `engine_hung` within
  40 s (see [Status](#status)).
- `status` is sent once after `admitted`. Heartbeats carry only `in_flight`; GPU health arrives
  in `status.detail.gpu_health` on every 4th heartbeat. The box never sends the platform's own
  state names.
- The platform sends no `recheck_after_s`; rechecks are `order`s.
- `declared.max_in_flight` is always sent (64 unless configured), so the "missing counts as 8"
  rule is not needed by this box.
- The box checks a same-session challenge against the nonce's expiry and reuse itself.
- `heartbeat_s` below 1 counts as 1.
- A receipt `outcome` is `completed` or `interrupted` only.
- `engine_settings` contains no JSON floats. A fractional setting is a string (`"0.5"`), which
  the box parses. A float in the manifest makes the box drop the `load_model` order.
- `engine_settings` may include `limit_mm_per_prompt` and `max_pixels`. `limit_mm_per_prompt`
  is an integer from 1 to 64 and becomes `--limit-mm-per-prompt` followed by `{"image":N}`.
  `max_pixels` is an integer from 784 to 67108864 and becomes `--mm-processor-kwargs` followed
  by `{"max_pixels":N}`. Both values are compact JSON with no spaces. If a key is absent, that
  flag is absent. A customer request that contains `mm_processor_kwargs` still has that field
  removed; it is not an engine setting.
- `engine_settings` may include `speculative_config`, `reasoning_parser` and `ngram_cpu_offload`
  (9 Dec). `speculative_config` is exactly `{"method": "mtp",
  "num_speculative_tokens": N}` with N from 1 to 4 and no other field; it becomes one compact
  `--speculative-config` and is refused together with `toploc_layer` (both use the engine's one
  speculative slot). `reasoning_parser` is one of `deepseek_r1`, `deepseek_v3`, `glm45`,
  `glm47`, `granite`, `mistral`, `qwen3` and becomes `--reasoning-parser`. `ngram_cpu_offload` is a
  boolean; `true` becomes `--engram-config {"cpu_offload":true}` (Qwen4's n-gram table in host
  memory; needs an engine build that knows the flag), `false` adds nothing.
- Heartbeat, engine settings and features: `settings_digest` is the lowercase
  hex sha256 of the canonical JSON (sorted keys, no spaces, UTF-8 unescaped) of the manifest's
  `engine_settings` the serving engine started with, sent while active. It is an echo for display;
  the signed manifest and the attestation remain the lock. The counts, each since the agent
  started and sent only above 0 (so a feature that is off sends nothing): `spec_drafted_tokens`
  and `spec_accepted_tokens` (the engine's speculative-decoding counters), `tool_requests`
  (requests that offered tools), `tool_calls_parsed` (answers that carried `tool_calls`),
  `reasoning_replies` (answers with a reasoning field), `blank_replies` (answers that ended
  with finish reason `stop` and no answer text or tool call; 28 Dec), `image_requests` and `image_failed`
  (requests with an image part, and those that did not complete), `proofs_made` (TOPLOC proofs
  attached). Never request or answer text.
- `engine_settings` may include `tokenizer_mode`, `language_model_only` and a `chat_template`
  one folder down. `tokenizer_mode` is only `"hf"` and becomes `--tokenizer-mode hf` (a model
  whose own tokenizer mode needs its Python code, such as Qwen4, is served with the plain
  tokenizer). `language_model_only` is a boolean; `true` becomes `--language-model-only`
  (images off, so no image processor is loaded) and is refused together with
  `limit_mm_per_prompt` or `max_pixels`. `chat_template` is `name` or `folder/name` among the
  model's own files: each part a plain name, never `.`, `..` or absolute, and after symlinks
  the file is still at that place in the model folder. `trust_remote_code` stays refused.
- `trishool.cache_salt` is required. The box sets the engine request's `cache_salt` from it and
  ignores a customer `cache_salt`. `stream_options` is passed through, with `include_usage: true`
  added when missing. The engine is started with `--enable-prompt-tokens-details`, so usage can
  carry `prompt_tokens_details.cached_tokens`.
- `trishool.prefix` is optional. Heartbeat may add `kv_cache_pct`, `queued`, `gpu_errors` and
  `gpu_slowdown_ms`. `status.detail.engine` is optional. `cache_report` is a new message. A
  missing optional field is not an error.
- An `expires_at` at most 30 s in the past, or at most 90 s in the future, is accepted on
  orders, challenges and `load_model` nonces.
- Platform-side objects the box does not see (for example the platform's per-server records)
  are free to differ; the receipt check above is the contract.
- After `admitted`, `aes-256-gcm` is the line. The binary frame, the HKDF inputs, and the two
  direction keys are [Encrypted line](#encrypted-line). The hub copies the `line_crypt` vectors.
  `enc: none` remains only for a box whose insecure-line flag is on.
- Hugging Face weights (8 Dec 2026): `load_model.args.weights` is optional, `hf_ticket` and
  `hf_ticket_request` are new messages, `heartbeat` may carry `weights_root`, and an active
  `status` may carry `detail.weights_root`. wenc: `weights_key` may carry signed links (`urls`,
  `urls_expires_at`), renewed through the new `weights_urls_request` / `weights_urls`, and
  `load_model.args.weights_release_id` lets a settings-only release reuse its parent's files.
  The hub accepts all of them before any box sends them. See
  [Hugging Face weights](#hugging-face-weights).
- Engine start-up crash reason (9 Dec 2026): a `failed` `engine_crash` status may carry
  `detail.crash` (`reason`, `exit_code`, optional `signal` and `numbers`); see
  [Status](#status). Optional and backwards compatible.
- Disk room (9 Dec 2026): `load_model.args.disk` (`keep` or `replace`, absent = `keep`) and
  `protect`, the status steps `unloading_old_model` and `deleting_old_model` (in that order: a
  `replace` stops the engine before deleting), a mid-download `disk_full`, and the heartbeat's
  `box_disk_total_gib`, `disk_models`, and update `step` with `bytes_done` / `bytes_total`. The hub
  accepts the heartbeat fields before any box sends them. See
  [Making room on the disk](#making-room-on-the-disk).
- Loud steps (9 Dec 2026): one table of status steps (§Status); a `failed` status always carries
  its code, also after a reconnect; new codes `engine_heal_gave_up`, `line_dropped_during_proof` and
  the supervisor's start refusals; an engine that misses its start deadline is stopped. Optional
  for the platform: unknown codes are kept as they are.
- Stuck engine (13 Dec 2026): new code `engine_hung` (a serving engine alive but stuck), and
  the start-up no-sign-of-life rule (N5) acts: one restart, then `engine_start_stalled`. Both are
  class `load` in the failure-cause table, which ships on the platform before a box sends them.
  Both hold for updates too (model switch, rollout, rollback, settings change, restart): a stuck
  start fails that `load_model` or restart with `engine_start_stalled`.
  See [Status](#status).
- Unknown heartbeat fields (9 Dec 2026): the platform ignores a `heartbeat` field it does not
  know, whatever its value (before, only numbers, true/false and short text were ignored, and an
  unknown object or list closed the line). New heartbeat fields no longer need the hub first.
- Roll back after a failed keep load (9 Dec 2026): a `load_model` for the release a failed
  `keep` load left running takes that engine back at once (`proof`, then `active`
  `engine_ready`), without checking files or restarting.
- Download stall cap (9 Dec 2026): a stall is 5 minutes without a byte (was 15); the second
  stall, 10 minutes without a byte, fails the load `weights_download_stalled`, keeping the
  bytes so the next load resumes.
- Delete reported (9 Dec 2026): after deleting old models the box sends the status step
  `old_model_deleted` with `detail.bytes_freed`, then `delete_verified` or
  `delete_verify_failed` (a failed check of a folder still there fails the load `delete_failed`),
  and `disk_models` follows a download as it grows
  (before, the list was measured only after a delete or a load, so it showed a new model's folder
  at its first size until the model loaded). Optional for the platform; older platforms ignore it.
- Box state and reconcile (10 Dec 2026): `hello.declared.box_state`, `target_gen` on model orders, `order_result` `stale`, `in_progress`, `gives_up_mismatch` and `gpu_fault`, `gpu_fault_xid` (heartbeat, declared), step `draining`, heartbeat words `verifying` / `engine_starting` replacing `loading`, `clean` `reset` (staff full reset; `box_state` level 2, rev 16), status `observed_gen`, `serving_release`, `inventory`, `proof_kind`, the `clean` action, the failure-cause table and (training stage) `key_rotated`; all optional during rollout. See [Box state and reconcile](#box-state-and-reconcile).
- Training access (14 Dec 2026, training_rev 2): `ssh_open.to`, and new messages
  `training_keys` and `training_host_cert` (platform, control key) and `training_host_key`
  (box, session key). See [Training access](#training-access-box_statetrainingrev2-training_rev-2).
- Launcher order relay (15 Dec 2026): new order action `launcher_order`: an admin-signed launcher
  order, relayed unchanged to the box's launcher. See
  [Launcher order relay](#launcher-order-relay-box_statelauncher_order).
- Training flow control (15 Dec 2026, training_rev 3): new platform message `ssh_window` (line
  key): credit for a training session's box-to-laptop bytes. See
  [Training flow control](#training-flow-control-box_statetrainingrev3-training_rev-3).
- Binding 2 and the running engine (15 Dec 2026): `hello.declared.binding`, `evidence.engine`, the
  v2 report_data, the card's `subject.engine`, and status `engine_digest` (in every status). See
  [Evidence binding](#evidence-binding). Vectors: `report_data_binding2`, `box_state` status
  frames `bs_status_engine_digest*`, `declared_added.binding?`. A hub that refuses unknown status
  fields must take `engine_digest` before boxes that send it join.
- Fresh GPU evidence on request (20 Dec 2026): `hello.declared.customer_gpu`,
  `attest.gpu_evidence` and `attest_result.gpu_error`. See [Fresh GPU evidence on request](#fresh-gpu-evidence-on-request).
  A hub that refuses unknown declared fields must take `customer_gpu` before boxes that send
  it join.
- Served aliases (23 Dec 2026): `hello.declared.served_aliases` and `load_model.served_aliases`:
  a sealed body may name a renamed model's public id. See [Sealed requests](#sealed-requests).
  Vectors: `box_state.declared_added.served_aliases?`, `box_state.order_args.load_model.served_aliases?`.
  A hub that refuses unknown declared fields must take `served_aliases` before boxes that send
  it join.
- Served name update (26 Dec 2026): `hello.declared.served_name_update`, the order action
  `served_name_update` (`order_result` `not_serving`, `name_update_mismatch`) and
  `load_model.aliases_until`: a renamed model's new name reaches a serving box with no engine
  restart. See [Served name update](#served-name-update). Vectors:
  `box_state.declared_added.served_name_update?`, `box_state.order_args.load_model.aliases_until?`,
  `box_state.order_args.served_name_update`, frames `bs_order_served_name_update*`. A hub that refuses unknown declared fields must take
  `served_name_update` before boxes that send it join.
- Answer time limit (26 Dec 2026): `hello.declared.time_limit` and `request.time_limit_s` /
  `e2e_request.time_limit_s`: the box ends an answer at the platform's time limit (60 minutes by
  default for a streamed answer) instead of its own 600 seconds. See [Answer time limit](#answer-time-limit).
  Vectors: `messages.request` and `messages.e2e_request` (`time_limit_s`), frames
  `contract_request_time_limit*` and `contract_e2e_request_time_limit*`,
  `box_state.declared_added.time_limit?`. A hub that refuses unknown declared fields must take
  `time_limit` before boxes that send it join.
- Resuming an answer (26 Dec 2026): `hello.declared.resume` and `request.resume` /
  `e2e_request.resume`: the box passes `continue_final_message` and `add_generation_prompt` to its
  engine only on a request carrying `resume: true`. See [Resuming an answer](#resuming-an-answer).
  Vectors: `messages.request` and `messages.e2e_request` (`resume`),
  `box_state.declared_added.resume?`. A hub that refuses unknown declared fields must take
  `resume` before boxes that send it join.
- Request gate (31 Dec 2026): `hello.declared.request_gate`, `rules` on `request` and
  `e2e_request`, and `failed` code `request_refused` with `rule`, `param`, `limit`, `got`,
  `value`. See [Request gate](#request-gate). Vectors: `messages.request`,
  `messages.e2e_request` and `messages.failed`, `contract_*_rules*`,
  `contract_failed_request_refused*` and their refusals, `box_state.declared_added.request_gate?`.
  A hub that refuses unknown declared fields must take `request_gate` before boxes that send it
  join.
- Binding-1 fallback (23 Dec 2026): `evidence.binding_fallback`. A binding 2 box whose launcher
  gives no answer in time proves by binding 1 and says why. See [Evidence binding](#evidence-binding).
  A hub from before 23 Dec 2026 refuses such a proof (no `engine` from a binding 2 box).
- Engine log (13 Dec 2026): new box message `engine_log` (session key): the engine's whole
  guarded log, start-up and serving. See [Engine log](#engine-log). Vectors: `engine_log`,
  `contract_engine_log_*` and the `engine_log_*` refusals after the earlier frames.

## Test vectors

`tests/vectors/box_protocol_v1.json` holds:

- `public_keys`: three test keys. Each private key is the SHA-256 of the text
  `trishool box protocol v1 test <name>`. These are test keys only and are never used in a
  release.
- `valid`: one signed frame per message type, with its canonical bytes and the key that
  signed it. Ed25519 is deterministic, so each side can reproduce the exact `sig` of the
  messages it sends.
- `invalid`: frames each side must refuse, with the refusal code.
- `valid` and `invalid` also hold one frame for each added message type and shape (`status`,
  `weights_key`, `ssh_*`, `ssh_recording`, `hello` with `declared`, `evidence` bound to a
  nonce, for `load_model`, and `{}`, `done` with a receipt, an order for each action, an
  `order_result` refusing), and frames signed by the wrong key for their type. The cases of the
  tested draft come first and are unchanged.
- `report_data`: inputs and the expected digest, TDX report data and GPU nonce.
- `report_data_binding2`: one set of inputs bound three ways: binding 1, binding 2 with the
  compose's own engine, and binding 2 after a swap (`binding`, `engine`, then the same outputs).
- `receipt`: a signed receipt, its canonical bytes and signing input.
- `manifest`: a manifest, its signature and signing input.
- `weights_key`: a wrapped key with the box's X25519 test key, to unwrap.
- `line_crypt`: the HKDF vectors and the binary frames for the encrypted line. The hub copies
  this object and checks the same bytes. `valid` also gains `admitted_encrypted` and
  `admitted_plaintext` after the draft prefix, which stays byte-identical.
- `aci`: the customer card, the statement, `report_data` and the GPU nonce. The hub copies
  these bytes. `valid` also gains `hello_with_e2e`, `keys`, `attest` and `attest_result`
  after the earlier frames. The draft prefix stays byte-identical.
- `ppcie_evidence_v1.json` (a file of its own): a [PPCIe](#ppcie-proof) box's AttestGpu answer
  and nvattest NVSwitch output for one GPU nonce, and the `gpus` list built from them.
- `messages`: the [Messages](#messages) table as data: for each type its sender (`box`,
  `platform` or `both`), every body field with its type (`int`, `str`, `bool`, `object`,
  `str_list`) and which fields may be absent. Each side's own message table must equal it.
- `contract_*` cases at the end of `valid` and `invalid`: for every type, a frame without its
  optional fields, one with all of them, and frames with a missing field, an unknown field and
  each field of the wrong type. Each side runs every frame through the code it runs on the line:
  what it sends must pass its outgoing check, what it receives its incoming one.
- `box_state`: the [Box state and reconcile](#box-state-and-reconcile) contract: its message overlay, frames, gen decisions, `clean` cases, in-sync cases, failure causes and absence rules.
  `box_state.gpu_setup` holds a [GPU setup](#gpu-setup) report as a 2-GPU PPCIe box sends it,
  the unreadable shape, its error codes and the enum words.
  `box_state.training.rev2` holds the [Training access](#training-access-box_statetrainingrev2-training_rev-2)
  test SSH keys, host certificates and the box's rules as `cases`.

## NVSwitch reports: required or learn

Added 13 Dec 2026. The platform tells a multi-GPU box whether its NVSwitch reports
(`nvattest collect-evidence --device nvswitch`) are `required` or `learn` (learn-only), for
example on a cloud that hides its switches, or while the platform's "Check NVSwitch reports"
setting is at `learn`. Learn never skips: the box still tries, and never blocks on it.

- **Only to a box that says it understands it.** A box declares `switch_evidence: 1` in
  `hello.declared`. Only then do `challenge`, `attest`, and the `recheck` and `load_model` orders
  carry `switch_evidence`, always, as `"required"` or `"learn"`. A box that declared nothing never
  gets the field (its checks are strict) and collects as before. Absent means `required`.
- **`required`:** the box collects NVSwitch reports as before; a failure fails the proof.
- **`learn`:** the box tries to collect them, best effort, and sends whatever it gets. If
  collecting fails (an nvattest error, a timeout, a signing failure), it catches the failure,
  reports it, and stops trying for the rest of that boot. A try is cut off after 20 s. It never
  fails the join, a recheck, a load or an attest because of it. Every GPU is still proven in full.
- **The learning report:** in learn mode the box adds `switch_learning` to its evidence:
  `{"tried": bool, "collected": int, "error"?: str, "stopped": bool, "took_ms": int}`.
  `stopped` true (with `tried` false) = not tried this time because a try failed earlier this
  boot; `error` is a short code (`[a-z0-9_.:-]`, at most 64 characters),
  never free text. The platform keeps it with the check, checks any switch reports in shadow and
  never refuses on them; customers see the NVSwitch part as "not determined".
- **What the platform decides:** `learn` when the setting is at `learn`, or, for a box that
  already has a server, when its box type's GPU layout waives the NVLink check on the host of its
  last passed proof. A box at its first join has no known layout yet, so only the setting decides
  there. Any other value the hub reads from the platform is `required` (fail closed).
- **Rollout:** the hub ships first (an older hub refuses the declared field); then boxes may
  declare it.
