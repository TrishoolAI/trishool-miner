import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseRef, createRegistry } from '../src/image/registry.mjs';
import { fakeRegistry } from './support/fake-registry.mjs';
import { tarLayer } from './support/tar-builder.mjs';

test('parses Docker Hub shorthand, hosts, tags and digests', () => {
  const d = 'sha256:' + '1'.repeat(64);
  assert.deepEqual(parseRef(`vllm/vllm-openai@${d}`), { host: 'registry-1.docker.io', repo: 'vllm/vllm-openai', reference: d, digest: d });
  assert.deepEqual(parseRef(`python:3.12-slim@${d}`), { host: 'registry-1.docker.io', repo: 'library/python', reference: d, digest: d, tag: '3.12-slim' });
  assert.deepEqual(parseRef('ghcr.io/trishoolai/trishool-engine:dev'), { host: 'ghcr.io', repo: 'trishoolai/trishool-engine', reference: 'dev', tag: 'dev' });
  assert.deepEqual(parseRef('localhost:5000/a/b@' + d), { host: 'localhost:5000', repo: 'a/b', reference: d, digest: d });
});

test('pulls an image anonymously, picks linux/amd64 from an index and checks every digest', async () => {
  const reg = fakeRegistry();
  const layer = tarLayer([{ path: 'a', data: 'A' }]);
  const pushed = reg.push('org/img', { layers: [layer], history: [{ created_by: 'COPY a /' }] });
  const registry = createRegistry({ fetch: reg.fetch });

  const image = await registry.image(pushed.ref);

  assert.equal(image.manifestDigest, pushed.manifestDigest);
  assert.deepEqual(image.config.rootfs.diff_ids, [layer.diffId]);
  const blob = await registry.blob(image, image.manifest.layers[0].digest);
  assert.deepEqual(blob, layer.gz);
});

test('refuses a manifest or blob whose bytes do not hash to the digest asked for', async () => {
  const reg = fakeRegistry();
  const pushed = reg.push('org/img', { layers: [tarLayer([{ path: 'a', data: 'A' }])], history: [] });
  const registry = createRegistry({ fetch: reg.fetch });
  const image = await registry.image(pushed.ref);
  reg.tamperBlob(image.manifest.layers[0].digest, Buffer.from('evil'));

  await assert.rejects(registry.blob(image, image.manifest.layers[0].digest), /does not hash/);
  await assert.rejects(registry.image(`${reg.host}/org/img@sha256:${'0'.repeat(64)}`), /HTTP 404/);
});

test('says when a registry wants a login (not anonymous)', async () => {
  const registry = createRegistry({
    fetch: async (url) => (new URL(url).pathname === '/token'
      ? new Response('', { status: 403 })
      : new Response('', { status: 401, headers: { 'www-authenticate': 'Bearer realm="https://reg.test/token",service="reg.test"' } })),
  });

  await assert.rejects(registry.image(`reg.test/a/b@sha256:${'0'.repeat(64)}`), /anonymous pull refused/);
});
