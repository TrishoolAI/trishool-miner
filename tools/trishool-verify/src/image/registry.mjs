// Anonymous OCI registry client: the bearer-token flow ghcr.io, Docker Hub and Artifact Registry
// use for public images. Every manifest and blob is checked against its digest before use, so a
// registry (or anyone between) cannot swap bytes under a pinned digest.

import crypto from 'node:crypto';

const ACCEPT = [
  'application/vnd.oci.image.index.v1+json',
  'application/vnd.oci.image.manifest.v1+json',
  'application/vnd.docker.distribution.manifest.list.v2+json',
  'application/vnd.docker.distribution.manifest.v2+json',
].join(',');
const TIMEOUT_MS = 300_000;

const sha = (buf) => `sha256:${crypto.createHash('sha256').update(buf).digest('hex')}`;

/** `name[:tag][@digest]` → { host, repo, reference, tag?, digest? } (Docker Hub defaults applied). */
export function parseRef(ref) {
  let rest = ref;
  let digest;
  const at = rest.indexOf('@');
  if (at !== -1) {
    digest = rest.slice(at + 1);
    rest = rest.slice(0, at);
  }
  let tag;
  const colon = rest.lastIndexOf(':');
  if (colon > rest.lastIndexOf('/')) {
    tag = rest.slice(colon + 1);
    rest = rest.slice(0, colon);
  }
  const first = rest.split('/')[0];
  let host = 'registry-1.docker.io';
  let repo = rest;
  if (rest.includes('/') && (first.includes('.') || first.includes(':') || first === 'localhost')) {
    host = first === 'docker.io' ? host : first;
    repo = rest.slice(first.length + 1);
  }
  if (host === 'registry-1.docker.io' && !repo.includes('/')) repo = `library/${repo}`;
  const out = { host, repo, reference: digest ?? tag ?? 'latest' };
  if (digest) out.digest = digest;
  if (tag) out.tag = tag;
  return out;
}

export function createRegistry({ fetch = globalThis.fetch, platform = { os: 'linux', architecture: 'amd64' } } = {}) {
  const tokens = new Map();

  async function get(host, repo, path, accept) {
    const url = `https://${host}/v2/${repo}/${path}`;
    const headers = accept ? { Accept: accept } : {};
    const key = `${host}/${repo}`;
    if (tokens.has(key)) headers.Authorization = `Bearer ${tokens.get(key)}`;
    let answer = await fetch(url, { headers, signal: AbortSignal.timeout(TIMEOUT_MS) });
    if (answer.status === 401 && !tokens.has(key)) {
      const challenge = answer.headers.get('www-authenticate') ?? '';
      const realm = /realm="([^"]+)"/.exec(challenge)?.[1];
      const service = /service="([^"]+)"/.exec(challenge)?.[1];
      if (!realm) throw new Error(`${key}: the registry asked for a login it did not describe`);
      const tokenUrl = new URL(realm);
      if (service) tokenUrl.searchParams.set('service', service);
      tokenUrl.searchParams.set('scope', `repository:${repo}:pull`);
      const tokenAnswer = await fetch(tokenUrl.href, { signal: AbortSignal.timeout(TIMEOUT_MS) });
      if (!tokenAnswer.ok) throw new Error(`${key}: anonymous pull refused (token HTTP ${tokenAnswer.status})`);
      const body = await tokenAnswer.json();
      tokens.set(key, body.token ?? body.access_token);
      headers.Authorization = `Bearer ${tokens.get(key)}`;
      answer = await fetch(url, { headers, signal: AbortSignal.timeout(TIMEOUT_MS) });
    }
    if (answer.status === 401 || answer.status === 403) throw new Error(`${key}: anonymous pull refused (HTTP ${answer.status})`);
    if (!answer.ok) throw new Error(`${key}/${path}: HTTP ${answer.status}`);
    return { body: Buffer.from(await answer.arrayBuffer()), type: answer.headers.get('content-type') ?? '' };
  }

  async function manifestAt(host, repo, reference) {
    const { body, type } = await get(host, repo, `manifests/${reference}`, ACCEPT);
    const digest = sha(body);
    if (reference.startsWith('sha256:') && digest !== reference) {
      throw new Error(`${host}/${repo}: the manifest does not hash to ${reference}`);
    }
    const json = JSON.parse(body.toString('utf8'));
    return { json, digest, mediaType: json.mediaType ?? type };
  }

  /** The image for this platform: { ref, host, repo, digest, manifestDigest, manifest, config }. */
  async function image(ref) {
    const parsed = parseRef(ref);
    const top = await manifestAt(parsed.host, parsed.repo, parsed.reference);
    let manifest = top;
    if (Array.isArray(top.json.manifests)) {
      const pick = top.json.manifests.find(
        (m) => m.platform?.os === platform.os && m.platform?.architecture === platform.architecture,
      );
      if (!pick) throw new Error(`${ref}: no ${platform.os}/${platform.architecture} image in the index`);
      manifest = await manifestAt(parsed.host, parsed.repo, pick.digest);
    }
    const handle = { ref, host: parsed.host, repo: parsed.repo, digest: top.digest, manifestDigest: manifest.digest, manifest: manifest.json };
    handle.config = JSON.parse((await blob(handle, manifest.json.config.digest)).toString('utf8'));
    return handle;
  }

  async function blob(handle, digest) {
    const { body } = await get(handle.host, handle.repo, `blobs/${digest}`);
    if (sha(body) !== digest) throw new Error(`${handle.host}/${handle.repo}: blob does not hash to ${digest}`);
    return body;
  }

  /** Tags that point at this digest, read from the registry's tag list (a hint, not proof). */
  async function tagsOf(ref, digest, { limit = 40 } = {}) {
    const parsed = parseRef(ref);
    const { body } = await get(parsed.host, parsed.repo, 'tags/list');
    const list = JSON.parse(body.toString('utf8'));
    // Artifact Registry also lists digest → tags directly.
    if (list.manifest?.[digest]?.tag) return list.manifest[digest].tag;
    const hits = [];
    for (const tag of (list.tags ?? []).filter((t) => /(^|-)[0-9a-f]{7,40}(-|$)/.test(t)).slice(-limit)) {
      const m = await manifestAt(parsed.host, parsed.repo, tag);
      if (m.digest === digest) hits.push(tag);
    }
    return hits;
  }

  return { image, blob, tagsOf };
}
