// Receipt v2 (docs/hub_call.md §11) as the channel check reads it: the box's signature under a
// receipt key from the verified keyset, and the sealed fields that tie it to our one request.
// Fails closed: any doubt is a reason string, never a pass.

import { jcsBytes, verifyEd25519, fromHex } from '@phala/aci-verifier';
import { sha256Hex, SCHEME, CT_BYTES } from './scheme.mjs';

/** True only if `receipt` is signed by one of `signingKeys` (the keyset's ed25519 list). */
export async function checkReceiptSignature(receipt, signingKeys) {
  const key = signingKeys.find((k) => k?.algo === 'ed25519' && k.key_id === receipt?.key_id);
  if (key === undefined || typeof receipt.signature !== 'string') return false;
  const { signature, ...unsigned } = receipt;
  try {
    const publicKey = fromHex(key.public_key);
    // The key_id must name this key, or a keyset could list a key under another's id.
    if ((await sha256Hex(publicKey)).slice(0, 32) !== key.key_id.slice('ed25519:'.length)) return false;
    return await verifyEd25519(publicKey, new Uint8Array(Buffer.from(signature, 'base64url')), jcsBytes(unsigned));
  } catch {
    return false;
  }
}

/**
 * Every way a sealed receipt must agree with what we sent and opened. Returns the first
 * disagreement as a reason, or undefined when all agree.
 */
export async function receiptDisagreement(receipt, expected) {
  if (receipt === null || typeof receipt !== 'object') return 'the answer carried no receipt';
  if (receipt.v !== 2 || receipt.kind !== 'trishool-receipt') return 'the receipt is not a v2 trishool-receipt';
  if (!(await checkReceiptSignature(receipt, expected.signingKeys))) {
    return 'the receipt signature does not verify under a receipt key of the attested keyset';
  }
  // hub_call.md §11 allows null ("or null if none"); boxes before BX-28 send null. The signer is
  // still a key of the verified keyset, so null only means "not restated". A wrong value fails.
  const digest = receipt.workload_keyset_digest;
  if (digest !== null && digest !== expected.keysetDigest) {
    return `receipt workload_keyset_digest is not ours (${String(digest).slice(0, 24)})`;
  }
  const e2ee = receipt.e2ee ?? {};
  const wanted = [
    ['box.server_id', receipt.box?.server_id, expected.serverId],
    ['outcome', receipt.outcome, 'completed'],
    ['e2ee.scheme', e2ee.scheme, SCHEME],
    ['e2ee.response_sealed', e2ee.response_sealed, true],
    ['e2ee.e2ee_key_id', e2ee.e2ee_key_id, expected.e2eeKeyId],
    ['e2ee.request_blob_sha256', e2ee.request_blob_sha256, await sha256Hex(expected.blob)],
    ['e2ee.kem_ct_sha256', e2ee.kem_ct_sha256, await sha256Hex(expected.blob.subarray(0, CT_BYTES))],
    ['e2ee.response_key_sha256', e2ee.response_key_sha256, await sha256Hex(expected.responsePublicKey)],
    ['req_sha256', receipt.req_sha256, await sha256Hex(expected.plaintext)],
    ['resp_sha256', receipt.resp_sha256, expected.answerSha256],
  ];
  const wrong = wanted.find(([, got, want]) => got !== want);
  return wrong === undefined ? undefined : `receipt ${wrong[0]} is not ours (${String(wrong[1]).slice(0, 24)})`;
}
