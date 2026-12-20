// A fake NVIDIA NRAS v3 (attest + JWKS) signing ES384 tokens with a test key, and the report's
// nvidia block a box would send for a nonce: fresh evidence plus the measured boot record.

import crypto from 'node:crypto';

const b64u = (v) => Buffer.from(typeof v === 'string' ? v : JSON.stringify(v)).toString('base64url');

export function fakeNras({ result = true, ueid = '4370016311', eatNonce, measres = 'success', expired = false, signer } = {}) {
  const { privateKey, publicKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'P-384' });
  const other = crypto.generateKeyPairSync('ec', { namedCurve: 'P-384' }).privateKey;
  const jwk = { ...publicKey.export({ format: 'jwk' }), kid: 'nv-test', alg: 'ES384' };
  const now = Math.floor(Date.UTC(2026, 11, 20) / 1000);
  const sign = (claims) => {
    const head = b64u({ alg: 'ES384', kid: 'nv-test', typ: 'JWT' });
    const body = b64u({ iat: now, exp: expired ? now - 3600 : now + 3600, ...claims });
    const sig = crypto.sign('sha384', Buffer.from(`${head}.${body}`), { key: signer === 'other' ? other : privateKey, dsaEncoding: 'ieee-p1363' });
    return `${head}.${body}.${sig.toString('base64url')}`;
  };
  const calls = [];
  async function fetch(url, init = {}) {
    calls.push(url);
    if (url.endsWith('/.well-known/jwks.json')) return Response.json({ keys: [jwk] });
    if (url.endsWith('/v3/attest/gpu')) {
      const body = JSON.parse(init.body);
      const nonce = eatNonce ?? body.nonce;
      return Response.json([
        ['JWT', sign({ 'x-nvidia-overall-att-result': result, eat_nonce: nonce })],
        { 'GPU-0': sign({ eat_nonce: nonce, measres, ueid, hwmodel: 'GH100 A01 GSP BROM', 'x-nvidia-gpu-driver-version': '595.91.07', 'x-nvidia-gpu-vbios-version': '96.00.DB.00.02', secboot: true, dbgstat: 'disabled' }) },
      ]);
    }
    return new Response('', { status: 404 });
  }
  return { fetch, calls, now: () => now * 1000 };
}

/** The report's evidence.nvidia block and event log for a nonce, as the gateway builds them. */
export function nvidiaBlock(gpuNonce, { bootUeid = '4370016311', evidenceNonce = gpuNonce, error, measuredSha } = {}) {
  const fresh = [{ arch: 'HOPPER', certificate: 'Y2VydA==', evidence: 'ZXZpZA==', nonce: evidenceNonce }];
  const record = Buffer.from(JSON.stringify({ claims: [{ ueid: bootUeid, measres: 'success' }] }));
  const sha = crypto.createHash('sha256').update(record).digest('hex');
  const event = { version: 3, provider: 'nvidia', devices: 1, cc_mode: 'on', devtools: false, dbgstat: 'disabled', secboot: true, evidence_sha256: measuredSha ?? sha };
  return {
    nvidia: {
      nonce: gpuNonce,
      attest_gpu: error ? '' : { bundles: [{ vendor: 'nvidia', format: 'nvidia-nvattest-collect-evidence-json-v1', evidence: Buffer.from(JSON.stringify(fresh)).toString('hex') }] },
      boottime_gpu_evidence: [{ vendor: 'nvidia', format: 'nvidia-nvattest-boottime-json-v1', evidence: record.toString('hex') }],
      ...(error ? { error } : {}),
    },
    event_log: JSON.stringify([{ imr: 3, event_type: 134217729, digest: '00', event: 'gpu-attestation', event_payload: Buffer.from(JSON.stringify(event)).toString('hex') }]),
  };
}
