// A fake OCI registry (anonymous bearer-token flow, like ghcr, Docker Hub and Artifact Registry)
// for the tests: push images built from tar layers, then hand `fetch` to the code under test.

import crypto from 'node:crypto';

const sha = (buf) => `sha256:${crypto.createHash('sha256').update(buf).digest('hex')}`;
const MANIFEST = 'application/vnd.oci.image.manifest.v1+json';
const INDEX = 'application/vnd.oci.image.index.v1+json';
const LAYER = 'application/vnd.oci.image.layer.v1.tar+gzip';

export function fakeRegistry({ host = 'reg.test', token = true } = {}) {
  const blobs = new Map();
  const manifests = new Map();
  const calls = [];
  const put = (buf) => {
    const digest = sha(buf);
    blobs.set(digest, buf);
    return digest;
  };

  /** layers: [{ gz, diffId }]; history: [{ created_by, empty_layer? }]; config: the image config's `config`. */
  function push(repo, { layers, history, config = {}, tag, index = true }) {
    const configBlob = Buffer.from(JSON.stringify({
      architecture: 'amd64', os: 'linux', config,
      rootfs: { type: 'layers', diff_ids: layers.map((l) => l.diffId) }, history,
    }));
    const manifest = Buffer.from(JSON.stringify({
      schemaVersion: 2, mediaType: MANIFEST,
      config: { mediaType: 'application/vnd.oci.image.config.v1+json', digest: put(configBlob), size: configBlob.length },
      layers: layers.map((l) => ({ mediaType: LAYER, digest: put(l.gz), size: l.gz.length })),
    }));
    const manifestDigest = sha(manifest);
    manifests.set(`${repo}@${manifestDigest}`, { body: manifest, type: MANIFEST });
    let top = manifestDigest;
    if (index) {
      const idx = Buffer.from(JSON.stringify({
        schemaVersion: 2, mediaType: INDEX,
        manifests: [
          { mediaType: MANIFEST, digest: 'sha256:' + 'a'.repeat(64), size: 1, platform: { architecture: 'arm64', os: 'linux' } },
          { mediaType: MANIFEST, digest: manifestDigest, size: manifest.length, platform: { architecture: 'amd64', os: 'linux' } },
        ],
      }));
      top = sha(idx);
      manifests.set(`${repo}@${top}`, { body: idx, type: INDEX });
    }
    if (tag) manifests.set(`${repo}@${tag}`, manifests.get(`${repo}@${top}`));
    return { ref: `${host}/${repo}@${top}`, digest: top, manifestDigest };
  }

  async function fetch(url, init = {}) {
    const u = new URL(url);
    calls.push(u.pathname);
    if (u.hostname !== host) return new Response('no such host', { status: 599 });
    if (u.pathname === '/token') return Response.json({ token: 'anon' });
    if (token && init.headers?.Authorization !== 'Bearer anon') {
      return new Response('', { status: 401, headers: { 'www-authenticate': `Bearer realm="https://${host}/token",service="${host}"` } });
    }
    let m = u.pathname.match(/^\/v2\/(.+)\/manifests\/(.+)$/);
    if (m) {
      const found = manifests.get(`${m[1]}@${m[2]}`);
      return found ? new Response(found.body, { headers: { 'content-type': found.type } }) : new Response('', { status: 404 });
    }
    m = u.pathname.match(/^\/v2\/(.+)\/tags\/list$/);
    if (m) {
      const tags = [...manifests.keys()].filter((k) => k.startsWith(`${m[1]}@`) && !k.includes('@sha256:')).map((k) => k.split('@')[1]);
      return Response.json({ name: m[1], tags });
    }
    m = u.pathname.match(/^\/v2\/(.+)\/blobs\/(.+)$/);
    if (m) return blobs.has(m[2]) ? new Response(blobs.get(m[2])) : new Response('', { status: 404 });
    return new Response('', { status: 404 });
  }

  return { push, fetch, calls, host, tamperBlob: (digest, buf) => blobs.set(digest, buf) };
}
