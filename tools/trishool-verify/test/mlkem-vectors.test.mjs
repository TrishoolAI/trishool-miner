// The check's crypto against the shared spec vectors (tests/vectors in this repo), read as they are: the
// same files the miner's own tests and the platform's paired copy test against.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { readFileSync } from 'node:fs';
import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';
import { answerSha256, keyIdOf, sealRequest, toB64url } from '../src/mlkem/scheme.mjs';
import { checkReceiptSignature } from '../src/mlkem/receipt.mjs';

const vectors = new URL('../../../tests/vectors/', import.meta.url);
const read = (name) => JSON.parse(readFileSync(new URL(name, vectors), 'utf8'));
const aci = read('box_protocol_v1.json').aci;
const receipts = read('receipt_v2.json');

test('an ML-KEM-768 key from the spec seed is the spec card key (FIPS 203 d||z seed, as Python)', () => {
  const seed = crypto.createHash('sha512').update(aci.e2e_seed_text).digest();

  const pair = ml_kem768.keygen(new Uint8Array(seed));

  assert.equal(toB64url(pair.publicKey), aci.e2e_key);
});

test('the key id is mlkem768: and the first 32 hex of SHA-256 of the raw key', async () => {
  const raw = Buffer.from(aci.e2e_key, 'base64url');

  const id = await keyIdOf(raw);

  assert.equal(id, `mlkem768:${crypto.createHash('sha256').update(raw).digest('hex').slice(0, 32)}`);
});

test('a request sealed to the spec key opens with the spec private key', async () => {
  const seed = crypto.createHash('sha512').update(aci.e2e_seed_text).digest();
  const box = ml_kem768.keygen(new Uint8Array(seed));
  const body = { model: 'rel-1', messages: [{ role: 'user', content: 'Say hi.' }], max_tokens: 64 };

  const sealed = await sealRequest(aci.e2e_key, body);
  const ct = sealed.blob.subarray(0, 1088);
  const shared = ml_kem768.decapsulate(ct, box.secretKey);
  const key = Buffer.from(crypto.hkdfSync('sha256', shared, ct.subarray(0, 16), 'e2e-req-v1', 32));
  const sealedPart = Buffer.from(sealed.blob.subarray(1100));
  const decipher = crypto.createDecipheriv('chacha20-poly1305', key, sealed.blob.subarray(1088, 1100), { authTagLength: 16 });
  decipher.setAuthTag(sealedPart.subarray(-16));
  const plain = (await import('node:zlib')).gunzipSync(Buffer.concat([decipher.update(sealedPart.subarray(0, -16)), decipher.final()]));

  assert.deepEqual(Buffer.from(plain), Buffer.from(sealed.plaintext));
  assert.equal(sealed.headers.body_bytes, sealed.plaintext.length);
  assert.equal(JSON.parse(plain).e2e_response_pk, Buffer.from(sealed.responsePublicKey).toString('base64'));
});

test('the sealed receipt v2 vector verifies under its session key', async () => {
  const sealedReceipt = receipts.receipts.find((r) => r.e2ee !== null);
  const key = { key_id: sealedReceipt.key_id, algo: 'ed25519', public_key: Buffer.from(receipts.session_key, 'base64url').toString('hex') };

  const ok = await checkReceiptSignature(sealedReceipt, [key]);

  assert.equal(ok, true);
});

test('a receipt v2 vector with one field changed fails its signature', async () => {
  const sealedReceipt = { ...receipts.receipts.find((r) => r.e2ee !== null), status: 500 };
  const key = { key_id: sealedReceipt.key_id, algo: 'ed25519', public_key: Buffer.from(receipts.session_key, 'base64url').toString('hex') };

  const ok = await checkReceiptSignature(sealedReceipt, [key]);

  assert.equal(ok, false);
});

test('resp_sha256 of the vector answer is the vector hash', async () => {
  const answer = { choices: [{ message: { content: receipts.answer_text } }] };

  assert.equal(await answerSha256(answer), receipts.answer_resp_sha256);
});
