// Fresh GPU evidence (`gpu=fresh`): the box collected NVIDIA evidence for a GPU nonce derived
// from OUR nonce; NVIDIA's attestation service (NRAS v3) checks it and signs the result. This
// passes only if NVIDIA's ES384 tokens verify under NVIDIA's published keys, say the GPUs passed,
// carry our nonce, and name the same GPUs (UEIDs) as the boot record the VM measured into RTMR3.
// The event log behind RTMR3 is replayed by @phala/aci-verifier (id-4), so run this after it.
// Fails closed. The GPU evidence is sent to NVIDIA as is; nothing else leaves this machine.

import crypto from 'node:crypto';
import { attestationStatement } from '@phala/aci-verifier';

export const LINE_ID = 'gpu.fresh';
const TITLE = 'GPUs signed by NVIDIA over our nonce, the same GPUs the VM measured at boot';
const NRAS = 'https://nras.attestation.nvidia.com';
const TIMEOUT_MS = 60_000;
const LEEWAY_S = 60;

class GpuFailure extends Error {}
const refuse = (reason) => {
  throw new GpuFailure(reason);
};
const line = (status, detail) => ({ id: LINE_ID, title: TITLE, status, detail });

/** The GPU nonce for a keyset digest and our nonce: sha256 of the ACI statement. */
export function gpuNonceFor(keysetDigest, nonce) {
  return crypto.createHash('sha256').update(attestationStatement(keysetDigest, nonce)).digest('hex');
}

const decodeJson = (hex) => JSON.parse(Buffer.from(hex, 'hex').toString('utf8'));

async function verifyToken(token, keys, nowS) {
  const [head, body, signature] = String(token).split('.');
  if (!signature) refuse('NVIDIA returned a token that is not a JWT');
  const header = JSON.parse(Buffer.from(head, 'base64url').toString('utf8'));
  if (header.alg !== 'ES384') refuse(`NVIDIA token uses ${header.alg}, not ES384`);
  const jwk = keys.find((k) => k.kid === header.kid);
  if (!jwk) refuse(`NVIDIA token key ${header.kid} is not in NVIDIA's JWKS`);
  const key = await crypto.webcrypto.subtle.importKey('jwk', { kty: jwk.kty, crv: jwk.crv, x: jwk.x, y: jwk.y }, { name: 'ECDSA', namedCurve: 'P-384' }, false, ['verify']);
  const ok = await crypto.webcrypto.subtle.verify({ name: 'ECDSA', hash: 'SHA-384' }, key, Buffer.from(signature, 'base64url'), Buffer.from(`${head}.${body}`));
  if (!ok) refuse('NVIDIA token signature does not verify');
  const claims = JSON.parse(Buffer.from(body, 'base64url').toString('utf8'));
  if (typeof claims.exp === 'number' && nowS > claims.exp + LEEWAY_S) refuse('NVIDIA token has expired');
  if (typeof claims.nbf === 'number' && nowS + LEEWAY_S < claims.nbf) refuse('NVIDIA token is not valid yet');
  return claims;
}

/** The boot record's UEIDs, after checking it is the record measured into RTMR3. */
function measuredBootUeids(evidence) {
  const bundles = evidence.nvidia?.boottime_gpu_evidence ?? [];
  if (bundles.length !== 1) refuse(`expected one boot GPU record, the report has ${bundles.length}`);
  const record = Buffer.from(bundles[0].evidence, 'hex');
  const events = typeof evidence.event_log === 'string' ? JSON.parse(evidence.event_log) : evidence.event_log ?? [];
  const measured = events.filter((e) => e.event === 'gpu-attestation');
  if (measured.length !== 1) refuse('the event log has no single gpu-attestation event');
  const event = decodeJson(measured[0].event_payload);
  if (crypto.createHash('sha256').update(record).digest('hex') !== event.evidence_sha256) {
    refuse('the boot GPU record is not the one measured into RTMR3 (gpu-attestation event)');
  }
  const claims = JSON.parse(record.toString('utf8')).claims ?? [];
  if (claims.length !== event.devices) refuse(`the boot record has ${claims.length} GPUs, the measured event says ${event.devices}`);
  return claims.map((c) => String(c.ueid));
}

/** Check the report's fresh GPU evidence. `fetch`, `now` and the NRAS base are injectable. */
export async function checkFreshGpu({ report, nonce, keysetDigest, fetch = globalThis.fetch, now = Date.now, nras = NRAS }) {
  const evidence = { };
  try {
    const detail = await run();
    return { ...line('pass', detail), evidence };
  } catch (error) {
    if (!(error instanceof GpuFailure)) throw error;
    return { ...line('fail', error.message), evidence };
  }

  async function run() {
    const ev = report?.attestation?.evidence ?? {};
    const nvidia = ev.nvidia;
    if (!nvidia) refuse('the report has no NVIDIA evidence');
    if (nvidia.error) refuse(`the box sent no fresh GPU evidence: ${nvidia.error}${nvidia.error === 'gpu_busy' ? ' (try again in a few minutes)' : ''}`);
    const expected = gpuNonceFor(keysetDigest, nonce);
    evidence.gpu_nonce = expected;
    if (nvidia.nonce !== expected) refuse('the report states another GPU nonce than sha256(statement for our nonce)');
    const body = typeof nvidia.attest_gpu === 'string' ? (nvidia.attest_gpu ? JSON.parse(nvidia.attest_gpu) : {}) : nvidia.attest_gpu;
    const bundles = body?.bundles ?? [];
    if (bundles.length !== 1) refuse(`expected one fresh GPU evidence bundle, got ${bundles.length}`);
    const list = decodeJson(bundles[0].evidence);
    if (!Array.isArray(list) || list.length === 0) refuse('the fresh GPU evidence lists no GPUs');
    if (list.some((g) => String(g.nonce).toLowerCase() !== expected)) refuse('the fresh GPU evidence was collected for another nonce');
    const bootUeids = measuredBootUeids(ev);

    const answer = await fetch(`${nras}/v3/attest/gpu`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'User-Agent': 'trishool-verify' },
      body: JSON.stringify({ nonce: expected, arch: list[0].arch, claims_version: '3.0', evidence_list: list.map((g) => ({ certificate: g.certificate, evidence: g.evidence })) }),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!answer.ok) refuse(`NVIDIA NRAS answered HTTP ${answer.status}`);
    const [overall, perGpu] = await answer.json();
    const jwks = await fetch(`${nras}/.well-known/jwks.json`, { headers: { 'User-Agent': 'trishool-verify' }, signal: AbortSignal.timeout(TIMEOUT_MS) });
    if (!jwks.ok) refuse(`NVIDIA JWKS answered HTTP ${jwks.status}`);
    const keys = (await jwks.json()).keys ?? [];
    const nowS = Math.floor(now() / 1000);
    const top = await verifyToken(overall?.[1], keys, nowS);
    if (top['x-nvidia-overall-att-result'] !== true) refuse('NVIDIA: overall attestation result is not true');
    if (top.eat_nonce !== expected) refuse('NVIDIA: eat_nonce is not our GPU nonce');
    const gpus = [];
    for (const [name, token] of Object.entries(perGpu ?? {})) {
      const c = await verifyToken(token, keys, nowS);
      if (c.eat_nonce !== expected) refuse(`NVIDIA ${name}: eat_nonce is not our GPU nonce`);
      if (c.measres !== 'success') refuse(`NVIDIA ${name}: measurements ${c.measres}`);
      gpus.push({ name, ueid: String(c.ueid), hwmodel: c.hwmodel, driver: c['x-nvidia-gpu-driver-version'], vbios: c['x-nvidia-gpu-vbios-version'], secboot: c.secboot, dbgstat: c.dbgstat });
    }
    if (gpus.length !== list.length) refuse(`NVIDIA judged ${gpus.length} GPUs, the evidence has ${list.length}`);
    evidence.gpus = gpus;
    const fresh = gpus.map((g) => g.ueid).sort();
    const boot = [...bootUeids].sort();
    if (JSON.stringify(fresh) !== JSON.stringify(boot)) refuse('the fresh GPUs (UEIDs) are not the GPUs of the measured boot record');
    const models = [...new Set(gpus.map((g) => g.hwmodel))].join(', ');
    return `${gpus.length} GPU${gpus.length === 1 ? '' : 's'} (${models}, driver ${gpus[0].driver}) passed NRAS v3 for our nonce ${expected.slice(0, 16)}…; tokens verify under NVIDIA's JWKS; same UEIDs as the boot record in RTMR3`;
  }
}
