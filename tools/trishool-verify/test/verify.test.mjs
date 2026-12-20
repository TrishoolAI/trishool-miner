// The combined run: which checks run, on what, and the one verdict. Every part is a fake here;
// each part has its own tests. "No" cases first.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { verifyBox, imagesOfCompose } from '../src/verify.mjs';

const D = (c) => `sha256:${c.repeat(64)}`;
const COMPOSE = JSON.stringify({
  docker_compose_file: [
    'services:',
    '  "agent":',
    `    "image": "reg.test/org/trishool-agent@${D('a')}"`,
    '  engine:',
    `    image: ghcr.io/x/trishool-engine@${D('e')}`,
    '  training:',
    `    image: 'ghcr.io/x/trishool-training@${D('t')}'`,
    '  helper:',
    `    image: "reg.test/org/trishool-agent@${D('a')}"`,
  ].join('\n'),
});

function report({ engine = D('e') } = {}) {
  return {
    api_version: 'aci/1',
    workload_keyset_digest: D('k'),
    attestation: {
      workload_keyset: { subject: { engine: { digest: engine } } },
      evidence: { app_compose: COMPOSE, nvidia: {} },
      source_provenance: { image_provenance: { images: [{ digest: D('a'), repo_commit: 'abc1234', dockerfile: 'image/agent.Dockerfile', build_args: null }] } },
    },
    trishool: { server_id: 'box-1' },
  };
}

function parts({ fail = {}, engine } = {}) {
  const calls = { images: [], gpu: 0, channel: 0 };
  const phala = ['id-1', 'id-2', 'id-3', 'id-4'].map((id) => ({ id, title: id, status: fail[id] ? 'fail' : 'pass' }));
  return {
    calls,
    fetch: async (url) => {
      if (url.includes('/v1/public/attestations')) return Response.json({ references: [{ compose_hash: 'c1', approved: true }, { compose_hash: 'c2', approved: false }, { compose_hash: null, approved: true }] });
      return new Response(JSON.stringify(report({ engine })), { headers: { 'content-type': 'application/json' } });
    },
    transcriptOf: async () => ({ lines: [...phala, { id: 'id-5', title: 'custody', status: 'skip' }, { id: 'id-6', title: 'channel', status: 'fail' }], composeHash: 'c1', verification: { workloadKeysetDigest: D('k') } }),
    checkChannel: async (o) => { calls.channel += 1; calls.channelCompose = o.acceptedComposeHashes; return { line: { id: 'id-6.mlkem', title: 'mlkem', status: fail.mlkem ? 'fail' : 'pass' }, evidence: {} }; },
    checkFreshGpu: async () => { calls.gpu += 1; return { id: 'gpu.fresh', title: 'gpu', status: fail.gpu ? 'fail' : 'pass' }; },
    checkImage: async (o) => { calls.images.push(o); return { image: o.ref, status: fail.image ? 'fail' : 'pass', problems: [], layers: [] }; },
  };
}

const run = (p, extra = {}) => verifyBox({ gateway: 'https://gw.test', model: 'm', apiKey: 'trsk_x', ...p, ...extra });

test('NOT VERIFIED when a Phala check fails, and nothing that leans on it passes in its place', async () => {
  const p = parts({ fail: { 'id-1': true } });

  const result = await run(p, { gpu: 'fresh' });

  assert.equal(result.verified, false);
  assert.equal(result.lines.find((l) => l.id === 'gpu.fresh').status, 'fail');
  assert.equal(p.calls.gpu, 0);
});

test('NOT VERIFIED when the ML-KEM channel, the fresh GPUs or an image fails', async () => {
  for (const what of ['mlkem', 'gpu', 'image']) {
    const result = await run(parts({ fail: { [what]: true } }), { gpu: 'fresh' });
    assert.equal(result.verified, false, what);
  }
});

test('without --accept-compose the approved hashes come from the platform list, and the table says so', async () => {
  const p = parts();

  const result = await run(p);

  assert.deepEqual(p.calls.channelCompose, ['c1']);
  assert.match(result.notes.join(' '), /platform's public list/);
});

test('the images checked are the measured compose\'s, once each; training is built on the compose\'s engine', async () => {
  const p = parts();

  await run(p);

  const refs = p.calls.images.map((o) => o.ref);
  assert.deepEqual(refs, [`reg.test/org/trishool-agent@${D('a')}`, `ghcr.io/x/trishool-engine@${D('e')}`, `ghcr.io/x/trishool-training@${D('t')}`]);
  assert.equal(p.calls.images[0].commit, 'abc1234');
  assert.equal(p.calls.images[2].buildArgs.ENGINE_IMAGE, `ghcr.io/x/trishool-engine@${D('e')}`);
});

test('an engine the keyset names apart from the compose\'s is checked too', async () => {
  const p = parts({ engine: D('f') });

  await run(p);

  assert.ok(p.calls.images.some((o) => o.ref === `ghcr.io/x/trishool-engine@${D('f')}`));
});

test('VERIFIED when everything passes; id-5 is shown as not checked and does not count', async () => {
  const result = await run(parts(), { gpu: 'fresh' });

  assert.equal(result.verified, true);
  assert.equal(result.lines.find((l) => l.id === 'id-5').status, 'skip');
  assert.ok(result.lines.some((l) => l.id === 'gpu.fresh'));
});

test('reads every image line of a compose, quoted or not', () => {
  assert.deepEqual(imagesOfCompose(COMPOSE), [`reg.test/org/trishool-agent@${D('a')}`, `ghcr.io/x/trishool-engine@${D('e')}`, `ghcr.io/x/trishool-training@${D('t')}`]);
});

test('a saved report is checked without the gateway; the live channel check is shown as not run', async () => {
  const p = parts();
  const fetch = async (url) => {
    if (url.includes('/v1/aci/attestation')) throw new Error('must not fetch a report');
    return p.fetch(url);
  };

  const result = await run({ ...p, fetch }, { savedReport: report(), nonce: 'a'.repeat(64), gpu: 'fresh' });

  assert.equal(result.lines.find((l) => l.id === 'id-6.mlkem').status, 'skip');
  assert.equal(p.calls.channel, 0);
  assert.equal(result.saved_report, true);
  assert.equal(result.verified, true);
});

test('a saved report without its nonce is refused', async () => {
  await assert.rejects(run(parts(), { savedReport: report() }), /nonce/);
});
