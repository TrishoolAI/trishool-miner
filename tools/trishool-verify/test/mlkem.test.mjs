// The channel check against a fake gateway and box: one pass, then every way it must fail.
// "No" cases first. Phala's transcript is stood in (fakeTranscriptOf): its quote check needs a
// real TDX quote; the live run in the PR covers the real tool.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { checkChannel } from '../src/mlkem/check.mjs';
import { makeBox, keysetOf, fakeGateway, fakeTranscriptOf } from './support/fake-world.mjs';

const honest = makeBox('honest');
const other = makeBox('other');
const NOW = 1_800_000_000_000;

function run(world, overrides = {}) {
  return checkChannel({
    base: 'https://gw.test',
    model: 'm',
    apiKey: 'trsk_test',
    acceptedComposeHashes: ['abc'],
    fetch: world.fetch,
    transcriptOf: fakeTranscriptOf(),
    verifyReceipt: async () => ({ ok: true, checks: [] }),
    now: () => NOW,
    ...overrides,
  });
}

test('fails without sending a chat when Phala id-2 fails', async () => {
  const world = fakeGateway({ reportBox: honest });

  const result = await run(world, { transcriptOf: fakeTranscriptOf({ fail: { 'id-2': 'digest mismatch' } }) });

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /id-2/);
  assert.equal(world.calls.chat, 0);
});

test('fails when no compose hash is pinned', async () => {
  const world = fakeGateway({ reportBox: honest });

  const result = await run(world, { acceptedComposeHashes: [] });

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /compose/);
  assert.equal(world.calls.chat, 0);
});

test('fails on a stale keyset (not_after passed)', async () => {
  const world = fakeGateway({ reportBox: honest, keyset: keysetOf(honest, { notAfter: NOW / 1000 - 1 }) });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /expired/);
  assert.equal(world.calls.chat, 0);
});

test('fails when the keyset key_id does not name its key', async () => {
  const keyset = keysetOf(honest);
  keyset.e2ee_public_keys[0].key_id = 'mlkem768:00000000000000000000000000000000';
  const world = fakeGateway({ reportBox: honest, keyset });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /key_id/);
});

test('fails when the report names another box than its keyset', async () => {
  const world = fakeGateway({ reportBox: honest, reportServerId: other.replica });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /another box/);
  assert.equal(world.calls.chat, 0);
});

test('fails on a swapped key: the keyset lists a key the serving box does not hold', async () => {
  const world = fakeGateway({ reportBox: honest, keyset: keysetOf(honest, { e2eKey: other.e2eKey }) });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /e2e_open_failed/);
});

test('fails on a stale key: the box has rotated away from the attested key', async () => {
  const rotated = { ...honest, kem: other.kem };
  const world = fakeGateway({ reportBox: honest, servingBox: rotated });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /e2e_open_failed/);
});

test('fails when another box answers (the request is routed elsewhere)', async () => {
  const world = fakeGateway({ reportBox: honest, servingBox: other });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.equal(world.calls.chat, 1);
});

test('fails when the answer is sealed to a key other than our one-time reply key', async () => {
  const { ml_kem768 } = await import('@noble/post-quantum/ml-kem.js');
  const world = fakeGateway({ reportBox: honest, tamper: { sealToKey: Buffer.from(ml_kem768.keygen().publicKey) } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /does not open/);
});

test('fails when the receipt is signed by another box', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { signWith: other.session.privateKey } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /signature/);
});

test('fails when the receipt names another box', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { serverId: other.replica } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /server_id/);
});

test('fails when the receipt says the box opened a different blob', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { blobSha256: 'ab'.repeat(32) } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /request_blob_sha256/);
});

test('fails when the receipt was changed after signing', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { afterSigning: { outcome: 'interrupted' } } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /signature/);
});

test('fails when the receipt names another keyset digest', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { keysetDigest: `sha256:${'cd'.repeat(32)}` } });

  const result = await run(world);

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /workload_keyset_digest/);
});

test('passes with a note when the receipt leaves the keyset digest null (spec allows it)', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { keysetDigest: null } });

  const result = await run(world);

  assert.equal(result.line.status, 'pass', result.line.detail);
  assert.match(result.line.detail, /does not restate the keyset digest/);
});

test('fails when the ACI receipt does not verify', async () => {
  const world = fakeGateway({ reportBox: honest, tamper: { aciReceipt: { receipt_id: 'rcpt-01JF0000000000000000000000' } } });

  const result = await run(world, { verifyReceipt: async () => ({ ok: false, checks: [{ name: 'signature', ok: false }] }) });

  assert.equal(result.line.status, 'fail');
  assert.match(result.line.detail, /ACI receipt/);
});

test('passes when the attested box opens our request and answers under our reply key', async () => {
  const world = fakeGateway({ reportBox: honest });

  const result = await run(world);

  assert.equal(result.line.status, 'pass', result.line.detail);
  assert.equal(result.line.id, 'id-6.mlkem');
  assert.match(result.line.detail, new RegExp(honest.replica));
  assert.equal(world.calls.chatHeaders.get('x-trishool-box'), honest.replica);
  assert.equal(world.calls.chatHeaders.get('x-trishool-route-token'), 'tok-1');
});

test('the result carries no prompt or answer text', async () => {
  const world = fakeGateway({ reportBox: honest });

  const result = await run(world);

  assert.doesNotMatch(JSON.stringify(result.evidence), /"ok"|content|messages/);
});
