// Checks an ACI receipt with Phala's own verifier (@phala/aci-verifier 0.11.1), as a client would.
//
//   npm i --prefix /tmp/aci @phala/aci-verifier@0.11.1
//   NODE_PATH=/tmp/aci/node_modules node verify.mjs file out.json      (fake_box.py's output)
//   NODE_PATH=/tmp/aci/node_modules node verify.mjs vector ../../vectors/aci_receipt.json
//   ACI_API_KEY=trsk_... NODE_PATH=... node verify.mjs live https://api-dev.trishool.ai rcpt-...
//
// live: fetches the receipt (?format=aci) with your key, then the box's attestation report for a
// fresh nonce (model and server_id from the receipt), checks the report binds the keyset to its
// quote, then verifyReceipt against that keyset. Exit 0 only when every check passes.
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { randomBytes } from 'node:crypto';

const require = createRequire(import.meta.url);
const sdk = await import(require.resolve('@phala/aci-verifier'));
const [mode, a, b] = process.argv.slice(2);

function report(name, result) {
  for (const check of result.checks) console.log(`${check.ok ? 'PASS' : 'FAIL'} ${name}.${check.name}${check.detail ? ' ' + check.detail : ''}`);
  return result.ok;
}

let ok = true;
if (mode === 'file') {
  const box = JSON.parse(readFileSync(a, 'utf8'));
  const digest = await sdk.computeKeysetDigest(box.keyset);
  console.log(`${digest === box.keyset_digest ? 'PASS' : 'FAIL'} keyset digest recomputed`);
  ok = digest === box.keyset_digest;
  ok = report('verifyReceipt', await sdk.verifyReceipt(box.receipt, box.keyset, digest)) && ok;
  const request = await sdk.checkRequestBodyHash(box.receipt, box.request_body);
  console.log(`${request ? 'PASS' : 'FAIL'} checkRequestBodyHash (the body the box processed)`);
  ok = request && ok;
} else if (mode === 'vector') {
  const vector = JSON.parse(readFileSync(a, 'utf8'));
  const keyset = {
    not_after: vector.aci_receipt.served_at + 1,
    receipt_signing_keys: [{ key_id: vector.aci_receipt.key_id, algo: 'ed25519', public_key: vector.session_public_hex }],
    e2ee_public_keys: [],
  };
  ok = report('verifyReceipt', await sdk.verifyReceipt(vector.aci_receipt, keyset, vector.aci_receipt.workload_keyset_digest));
} else if (mode === 'live') {
  const base = a.replace(/\/$/, '');
  const auth = { Authorization: `Bearer ${process.env.ACI_API_KEY}` };
  const got = await fetch(`${base}/v1/aci/receipts/${encodeURIComponent(b)}?format=aci`, { headers: auth });
  if (!got.ok) throw new Error(`receipt fetch: HTTP ${got.status}`);
  const receipt = await got.json();
  const box = receipt.event_log.find((e) => e.type === 'trishool.box');
  const nonce = randomBytes(32).toString('hex');
  const query = new URLSearchParams({ model: receipt.model ?? '', nonce, server_id: box.server_id });
  const att = await fetch(`${base}/v1/aci/attestation?${query}`, { headers: auth });
  if (!att.ok) throw new Error(`attestation fetch: HTTP ${att.status}`);
  const binding = await sdk.verifyReportBinding(await att.json(), nonce);
  ok = report('verifyReportBinding', binding);
  if (binding.keyset) ok = report('verifyReceipt', await sdk.verifyReceipt(receipt, binding.keyset, binding.workloadKeysetDigest)) && ok;
} else {
  console.error('usage: verify.mjs file|vector|live ...');
  process.exit(2);
}
console.log(ok ? 'ALL PASS' : 'FAILED');
process.exit(ok ? 0 : 1);
