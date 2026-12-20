// A fake gateway and sealed box for the check's tests, written from box protocol v1 ("Sealed
// requests") and hub_call.md §11 (receipt v2), apart from src/, with node:crypto for HKDF,
// ChaCha20-Poly1305, gzip and Ed25519 (only ML-KEM comes from @noble). Tests only.

import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';

const CT = 1088;
const NONCE = 12;
const SCHEME = 'mlkem768-hkdf-sha256-chacha20poly1305-gzip';

const sha256 = (bytes) => crypto.createHash('sha256').update(bytes).digest('hex');
const short = (prefix, bytes) => `${prefix}:${sha256(bytes).slice(0, 32)}`;

function sorted(value) {
  if (Array.isArray(value)) return `[${value.map(sorted).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    return `{${Object.keys(value).sort().map((k) => `${JSON.stringify(k)}:${sorted(value[k])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function key(shared, ct, info) {
  return Buffer.from(crypto.hkdfSync('sha256', shared, ct.subarray(0, 16), info, 32));
}

function chachaOpen(k, nonce, sealed) {
  const decipher = crypto.createDecipheriv('chacha20-poly1305', k, nonce, { authTagLength: 16 });
  decipher.setAuthTag(sealed.subarray(sealed.length - 16));
  return Buffer.concat([decipher.update(sealed.subarray(0, sealed.length - 16)), decipher.final()]);
}

function chachaSeal(k, nonce, plain) {
  const cipher = crypto.createCipheriv('chacha20-poly1305', k, nonce, { authTagLength: 16 });
  return Buffer.concat([cipher.update(plain), cipher.final(), cipher.getAuthTag()]);
}

/** One sealed box: an ML-KEM-768 card key, an Ed25519 session key, a replica id. */
export function makeBox(name) {
  const seed = crypto.createHash('sha512').update(`fake box ${name}`).digest();
  const kem = ml_kem768.keygen(new Uint8Array(seed));
  const session = crypto.generateKeyPairSync('ed25519');
  const sessionRaw = session.publicKey.export({ format: 'der', type: 'spki' }).subarray(-32);
  return {
    replica: `01a2797c-0000-7000-8000-${crypto.createHash('sha256').update(name).digest('hex').slice(0, 12)}`,
    kem,
    session,
    sessionRaw,
    e2eKey: Buffer.from(kem.publicKey).toString('base64url'),
  };
}

/** The keyset (ACI card) a box would publish, in the shape the miner's aci_card writes. */
export function keysetOf(box, { notAfter = 2_000_000_000, e2eKey = box.e2eKey } = {}) {
  return {
    subject: { replica: box.replica, release: 'box-dev-tee-d15' },
    not_after: notAfter,
    receipt_signing_keys: [
      { key_id: short('ed25519', box.sessionRaw), algo: 'ed25519', public_key: box.sessionRaw.toString('hex') },
    ],
    e2ee_public_keys: [
      { key_id: short('mlkem768', Buffer.from(e2eKey, 'base64url')), algo: 'mlkem768', public_key: e2eKey },
    ],
    tls_public_keys: [],
  };
}

export function digestOf(keyset) {
  return `sha256:${sha256(Buffer.from(sorted(keyset)))}`;
}

/**
 * Open a sealed request the way a box does and answer it: a whole answer sealed to the
 * customer's e2e_response_pk, and a receipt v2 signed with the session key. `tamper` changes
 * one thing, as a bad or impostor box would.
 */
export function boxAnswer(box, blobB64, keysetDigest, tamper = {}) {
  const blob = Buffer.from(blobB64, 'base64');
  const ct = blob.subarray(0, CT);
  let plain;
  try {
    const shared = Buffer.from(ml_kem768.decapsulate(new Uint8Array(ct), box.kem.secretKey));
    const opened = chachaOpen(key(shared, ct, 'e2e-req-v1'), blob.subarray(CT, CT + NONCE), blob.subarray(CT + NONCE));
    plain = zlib.gunzipSync(opened);
  } catch {
    return [{ type: 'failed', code: 'e2e_open_failed', by: 'box' }];
  }
  const body = JSON.parse(plain);
  const responseKey = Buffer.from(body.e2e_response_pk, 'base64');
  const answer = {
    id: 'chatcmpl-fake',
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
  };
  const sealTo = tamper.sealToKey ?? responseKey;
  const { cipherText, sharedSecret } = ml_kem768.encapsulate(new Uint8Array(sealTo));
  const answerCt = Buffer.from(cipherText);
  const nonce = crypto.randomBytes(NONCE);
  const sealed = chachaSeal(
    key(Buffer.from(sharedSecret), answerCt, 'e2e-resp-v1'),
    nonce,
    zlib.gzipSync(Buffer.from(JSON.stringify(answer))),
  );
  const event = { e2e: Buffer.concat([answerCt, nonce, sealed]).toString('base64'), usage: { prompt_tokens: 9, completion_tokens: 1 } };
  const receipt = {
    v: 2,
    kind: 'trishool-receipt',
    receipt_id: 'rcpt-01JF0000000000000000000000',
    request_id: 'chatcmpl-00000000000000000000000000000000',
    endpoint: '/v1/e2e/chat/completions',
    method: 'POST',
    status: 200,
    outcome: 'completed',
    finish_reason: 'stop',
    model: body.model,
    req_sha256: sha256(plain),
    resp_sha256: sha256(Buffer.from('ok\n[]')),
    box: { server_id: tamper.serverId ?? box.replica, box_release_id: 'r', attestation_id: 'a'.repeat(64) },
    workload_keyset_digest: 'keysetDigest' in tamper ? tamper.keysetDigest : keysetDigest,
    key_id: short('ed25519', box.sessionRaw),
    e2ee: {
      scheme: SCHEME,
      e2ee_key_id: short('mlkem768', Buffer.from(box.kem.publicKey)),
      kem_ct_sha256: sha256(ct),
      request_blob_sha256: tamper.blobSha256 ?? sha256(blob),
      response_key_sha256: sha256(responseKey),
      response_sealed: true,
    },
  };
  const signer = tamper.signWith ?? box.session.privateKey;
  receipt.signature = crypto.sign(null, Buffer.from(sorted(receipt)), signer).toString('base64url');
  if (tamper.afterSigning) Object.assign(receipt, tamper.afterSigning);
  const done = { type: 'done', receipt };
  if (tamper.aciReceipt) done.aci_receipt = tamper.aciReceipt;
  return [{ type: 'chunk', data: JSON.stringify(event) }, done];
}

/**
 * A fake gateway on a fetch function. `reportBox` publishes the report's keyset; `servingBox`
 * answers the sealed chat (a swap or a man in the middle when they differ).
 */
export function fakeGateway({ reportBox, servingBox = reportBox, keyset = keysetOf(reportBox), tamper = {}, reportServerId }) {
  const calls = { report: 0, chat: 0, chatHeaders: null };
  const digest = digestOf(keyset);
  const fetch = async (url, init = {}) => {
    const { pathname } = new URL(url);
    if (pathname === '/v1/aci/attestation') {
      calls.report += 1;
      const report = {
        api_version: 'aci/1',
        attestation: { workload_keyset: keyset },
        trishool: { server_id: reportServerId ?? reportBox.replica, model: 'm' },
      };
      return new Response(JSON.stringify(report), { status: 200, headers: { 'x-trishool-route-token': 'tok-1' } });
    }
    if (pathname === '/v1/e2e/chat/completions' && init.method === 'POST') {
      calls.chat += 1;
      calls.chatHeaders = new Headers(init.headers);
      const { blob } = JSON.parse(init.body);
      const lines = boxAnswer(servingBox, blob, digest, tamper);
      return new Response(lines.map((l) => JSON.stringify(l)).join('\n') + '\n', {
        status: 200,
        headers: { 'content-type': 'application/x-ndjson' },
      });
    }
    return new Response('{"error":{"code":"not_found"}}', { status: 404 });
  };
  return { fetch, calls, digest };
}

/** Phala's transcript, stood in: id-1..id-5 as given, the keyset and digest as verified. */
export function fakeTranscriptOf({ fail = {} } = {}) {
  return async (report) => {
    const keyset = report.attestation.workload_keyset;
    const ids = ['id-1', 'id-2', 'id-3', 'id-4'];
    const lines = ids.map((id) => ({ id, title: id, status: fail[id] ? 'fail' : 'pass', detail: fail[id] }));
    lines.push({ id: 'id-5', title: 'custody', status: 'skip' });
    lines.push({ id: 'id-6', title: 'channel', status: 'fail' });
    return { lines, verdict: { verified: false, line: 'NOT VERIFIED' }, verification: { keyset, workloadKeysetDigest: digestOf(keyset) } };
  };
}
