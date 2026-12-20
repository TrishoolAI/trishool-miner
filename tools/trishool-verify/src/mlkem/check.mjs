// ACI §9.1 check 6 for Trishool's ML-KEM channel, run beside @phala/aci-verifier: Phala's tool
// verifies the report (id-1..id-4); this sends ONE real sealed chat to the ML-KEM key of the
// verified keyset and passes only if the box's answer proves it holds that key and answered
// this request. Fails closed. Never keeps prompt or answer text: evidence is hashes and ids.

import { randomBytes } from 'node:crypto';
import { reportTranscript, verifyReceipt as phalaVerifyReceipt } from '@phala/aci-verifier';
import { ALGO, SCHEME, SealedError, answerSha256, cardKey, keyIdOf, openAnswer, sealRequest, sha256Hex, toB64 } from './scheme.mjs';
import { receiptDisagreement } from './receipt.mjs';

export const LINE_ID = 'id-6.mlkem';
const SECTION = '9.1(6)';
const TITLE = 'the channel actually used is bound to the attested keyset';
const REQUIRED = ['id-1', 'id-2', 'id-3', 'id-4'];
const ROUTE_TOKEN = 'x-trishool-route-token';
// A fixed, harmless probe: the check needs an answer, not its content.
const PROBE = { role: 'user', content: 'Reply with the single word: ok' };
const MAX_TOKENS = 64;
const TIMEOUT_MS = 120_000;

const line = (status, detail) => ({ id: LINE_ID, section: SECTION, title: TITLE, status, detail });

class ChannelFailure extends Error {}
const refuse = (reason) => {
  throw new ChannelFailure(reason);
};

/**
 * Run the check. `fetch`, `transcriptOf`, `verifyReceipt` and `now` are Phala's and the
 * platform's defaults; tests pass fakes.
 */
export async function checkChannel(options) {
  const evidence = { scheme: SCHEME, model: options.model };
  let phalaLines = [];
  try {
    const result = await run(options, evidence, (lines) => {
      phalaLines = lines;
    });
    return { line: line('pass', result), phalaLines, evidence };
  } catch (error) {
    if (!(error instanceof ChannelFailure || error instanceof SealedError)) throw error;
    return { line: line('fail', error.message), phalaLines, evidence };
  }
}

async function run(options, evidence, keepLines) {
  const {
    base, model, apiKey, acceptedComposeHashes = [],
    fetch = globalThis.fetch,
    transcriptOf = reportTranscript,
    verifyReceipt = phalaVerifyReceipt,
    now = Date.now,
  } = options;
  const gateway = base.replace(/\/+$/, '');
  const auth = { Authorization: `Bearer ${apiKey}` };

  // 1. A fresh report for our own nonce, verified by Phala's tool.
  const nonce = options.nonce ?? randomBytes(32).toString('hex');
  evidence.nonce = nonce;
  const reportUrl = `${gateway}/v1/aci/attestation?model=${encodeURIComponent(model)}&nonce=${nonce}`;
  const reportAnswer = await fetch(reportUrl, { headers: auth, signal: AbortSignal.timeout(TIMEOUT_MS) });
  evidence.report_http = reportAnswer.status;
  if (!reportAnswer.ok) refuse(`the attestation report answered HTTP ${reportAnswer.status}`);
  const report = await reportAnswer.json();
  const routeToken = reportAnswer.headers.get(ROUTE_TOKEN);
  const transcript = await transcriptOf(report, nonce, { online: true, acceptedComposeHashes });
  keepLines(transcript.lines);
  evidence.phala = transcript.lines.map(({ id, status }) => ({ id, status }));
  evidence.compose_hash = transcript.composeHash ?? null;
  const unpassed = REQUIRED.find((id) => !transcript.lines.some((l) => l.id === id && l.status === 'pass'));
  if (unpassed !== undefined) refuse(`${unpassed} did not pass in @phala/aci-verifier: no verified keyset to bind to`);
  // Phala's own E2EE binding demands a pinned release, or any dstack workload could present a key.
  if (acceptedComposeHashes.length === 0) refuse('pin the release with at least one accepted compose hash (§1.1)');

  // 2. The ML-KEM key and the box, from the verified keyset only.
  const keyset = transcript.verification?.keyset;
  const keysetDigest = transcript.verification?.workloadKeysetDigest;
  evidence.keyset_digest = keysetDigest ?? null;
  if (keyset === undefined || typeof keysetDigest !== 'string') refuse('Phala returned no verified keyset');
  if (!(typeof keyset.not_after === 'number' && now() < keyset.not_after * 1000)) refuse('the keyset has expired (not_after)');
  const keys = (keyset.e2ee_public_keys ?? []).filter((k) => k?.algo === ALGO);
  if (keys.length !== 1) refuse(`the verified keyset lists ${keys.length} ${ALGO} keys, not one`);
  const [key] = keys;
  const rawKey = cardKey(key.public_key);
  if ((await keyIdOf(rawKey)) !== key.key_id) refuse(`the keyset key_id ${key.key_id} does not name its key`);
  const serverId = keyset.subject?.replica;
  if (typeof serverId !== 'string' || serverId === '') refuse('the verified keyset names no box (subject.replica)');
  // trishool.server_id is outside the quote; it must agree with the bound replica, never replace it.
  if (report.trishool?.server_id !== serverId) refuse('the report names another box than its keyset');
  if (!routeToken) refuse('the gateway gave no route token with the report');
  evidence.e2ee_key_id = key.key_id;
  evidence.server_id = serverId;

  // 3. One real sealed chat to that key, on that box.
  const body = { model, messages: [PROBE], max_tokens: MAX_TOKENS, stream: false };
  const sealed = await sealRequest(key.public_key, body);
  evidence.request_blob_sha256 = await sha256Hex(sealed.blob);
  const chatAnswer = await fetch(`${gateway}/v1/e2e/chat/completions`, {
    method: 'POST',
    headers: { ...auth, 'Content-Type': 'application/json', 'X-Trishool-Box': serverId, 'X-Trishool-Route-Token': routeToken },
    body: JSON.stringify({ blob: toB64(sealed.blob), headers: sealed.headers }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
  evidence.chat_http = chatAnswer.status;
  const text = await chatAnswer.text();
  if (!chatAnswer.ok) refuse(`the sealed chat answered HTTP ${chatAnswer.status} ${errorCode(text)}`);
  const { events, done } = readLines(text);

  // 4. The answer opens only under our one-time reply key, which travelled inside the sealed
  //    request: whoever answered opened our request with the attested key.
  const whole = events.filter((e) => typeof e.e2e === 'string');
  if (whole.length !== 1) refuse(`expected one sealed answer, got ${whole.length}`);
  const answer = await openAnswer(sealed, whole[0]);

  // 5. The box's signed receipt ties that answer to this exact request and this keyset.
  const receipt = done?.receipt;
  evidence.receipt_id = receipt?.receipt_id ?? null;
  evidence.receipt_key_id = receipt?.key_id ?? null;
  const disagreement = await receiptDisagreement(receipt, {
    signingKeys: keyset.receipt_signing_keys ?? [],
    serverId,
    keysetDigest,
    e2eeKeyId: key.key_id,
    blob: sealed.blob,
    plaintext: sealed.plaintext,
    responsePublicKey: sealed.responsePublicKey,
    answerSha256: await answerSha256(answer),
  });
  if (disagreement !== undefined) refuse(disagreement);
  if (done.aci_receipt !== undefined) {
    const aci = await verifyReceipt(done.aci_receipt, keyset, keysetDigest);
    evidence.aci_receipt = aci.ok ? 'verified' : 'failed';
    if (!aci.ok || done.aci_receipt.receipt_id !== receipt.receipt_id) {
      refuse('the ACI receipt does not verify under the attested keyset');
    }
  } else {
    evidence.aci_receipt = 'absent';
  }

  evidence.receipt_names_keyset_digest = receipt.workload_keyset_digest !== null;
  const digestNote = evidence.receipt_names_keyset_digest ? '' : ' (the receipt does not restate the keyset digest: older box image)';
  return (
    `E2EE key ${key.key_id} (${ALGO}, ${SCHEME}): box ${serverId} opened our sealed request and ` +
    `answered under our one-time reply key; receipt ${receipt.receipt_id} signed by ${receipt.key_id} ` +
    `binds request blob ${evidence.request_blob_sha256.slice(0, 16)}… and the answer${digestNote}`
  );
}

/** The gateway's NDJSON lines: `chunk` (sealed events), `done` (receipts), `failed`. */
function readLines(text) {
  const events = [];
  let done;
  for (const raw of text.split('\n')) {
    if (raw.trim() === '') continue;
    const entry = JSON.parse(raw);
    if (entry.type === 'failed') refuse(`the box refused the sealed request: ${entry.code}`);
    if (entry.type === 'done') done = entry;
    if (entry.type === 'chunk') {
      for (const piece of String(entry.data).split('\n')) {
        const event = piece.trim().replace(/^data:/, '').trim();
        if (event.startsWith('{')) events.push(JSON.parse(event));
      }
    }
  }
  return { events, done };
}

function errorCode(text) {
  try {
    return JSON.parse(text)?.error?.code ?? '';
  } catch {
    return '';
  }
}
