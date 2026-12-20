import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { readLayer } from '../src/image/tar.mjs';
import { tarLayer } from './support/tar-builder.mjs';

const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');

test('reads files, dirs, symlinks, whiteouts and pax long names, with sha256 and diff id', async () => {
  const long = `opt/${'x'.repeat(120)}/file.py`;
  const { gz, diffId } = tarLayer([
    { path: 'opt/' },
    { path: 'opt/a.py', data: 'print(1)\n', mode: 0o755 },
    { path: 'opt/link', type: 'symlink', link: 'a.py' },
    { path: 'app/.wh.src', data: '' },
    { path: long, data: 'long' },
  ]);

  const layer = await readLayer(gz, 'application/vnd.oci.image.layer.v1.tar+gzip');

  assert.equal(layer.diffId, diffId);
  const byPath = Object.fromEntries(layer.entries.map((e) => [e.path, e]));
  assert.equal(byPath['opt'].type, 'dir');
  assert.equal(byPath['opt/a.py'].sha256, sha('print(1)\n'));
  assert.equal(byPath['opt/a.py'].mode, 0o755);
  assert.equal(byPath['opt/link'].type, 'symlink');
  assert.equal(byPath['opt/link'].link, 'a.py');
  assert.equal(byPath['app/src'].type, 'whiteout');
  assert.equal(byPath[long].sha256, sha('long'));
});

test('keeps the bytes only of the files asked for', async () => {
  const { gz } = tarLayer([{ path: 'a', data: 'A' }, { path: 'b', data: 'B' }]);

  const layer = await readLayer(gz, 'application/vnd.oci.image.layer.v1.tar+gzip', { keep: (p) => p === 'b' });

  const byPath = Object.fromEntries(layer.entries.map((e) => [e.path, e]));
  assert.equal(byPath.a.data, undefined);
  assert.equal(byPath.b.data.toString(), 'B');
});

test('an opaque-directory marker is its own kind', async () => {
  const { gz } = tarLayer([{ path: 'etc/.wh..wh..opq', data: '' }]);

  const layer = await readLayer(gz, 'application/vnd.oci.image.layer.v1.tar+gzip');

  assert.deepEqual(layer.entries.map((e) => [e.path, e.type]), [['etc', 'opaque']]);
});

test('refuses a layer media type it cannot read', async () => {
  await assert.rejects(readLayer(Buffer.alloc(0), 'application/x-unknown'), /media type/);
});
