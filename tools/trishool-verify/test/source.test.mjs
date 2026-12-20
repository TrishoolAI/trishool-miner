// The repository source: GitHub (public repo over HTTPS) and a local git clone.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { githubSource, gitSource } from '../src/image/source.mjs';

const FULL = 'f'.repeat(40);

function fakeGithub() {
  return async (url) => {
    if (url === 'https://api.github.com/repos/TrishoolAI/trishool-miner/commits/fffffff') return Response.json({ sha: FULL });
    if (url === `https://raw.githubusercontent.com/TrishoolAI/trishool-miner/${FULL}/image/a.Dockerfile`) return new Response('FROM x\n');
    if (url === `https://api.github.com/repos/TrishoolAI/trishool-miner/git/trees/${FULL}?recursive=1`) {
      return Response.json({ tree: [{ path: 'src', type: 'tree' }, { path: 'src/a.py', type: 'blob' }, { path: 'srcx/b.py', type: 'blob' }] });
    }
    return new Response('', { status: 404 });
  };
}

test('GitHub: a short commit resolves to the full one; files and folders at that commit', async () => {
  const source = githubSource(undefined, { fetch: fakeGithub() });

  assert.equal(await source.resolve('fffffff'), FULL);
  assert.equal((await source.file(FULL, 'image/a.Dockerfile')).toString(), 'FROM x\n');
  assert.equal(await source.file(FULL, 'nope'), undefined);
  assert.deepEqual(await source.list(FULL, 'src'), ['src/a.py']);
});

test('git: a folder is not a file; an unknown commit says to fetch', async () => {
  const source = gitSource(fileURLToPath(new URL('../../..', import.meta.url)));
  const head = await source.resolve('HEAD');

  assert.equal(await source.file(head, 'image'), undefined);
  assert.ok((await source.file(head, 'image/engine.Dockerfile')).length > 0);
  await assert.rejects(source.resolve('0'.repeat(40)), /git fetch/);
});
