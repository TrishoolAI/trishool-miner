// A small reader for image layers (tar, tar+gzip, tar+zstd): every entry with its kind, mode,
// size, link and sha256, and the layer's diff id (sha256 of the uncompressed tar, the value the
// image config lists). Whiteouts (`.wh.<name>`) become kind `whiteout` on <name>; `.wh..wh..opq`
// becomes kind `opaque` on its directory. Only the bytes `keep(path)` asks for are kept; `md5`
// adds each file's MD5 (dpkg's md5sums lists use it).

import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { promisify } from 'node:util';

const gunzip = promisify(zlib.gunzip);
const zstd = zlib.zstdDecompress ? promisify(zlib.zstdDecompress) : undefined;

const KINDS = { '0': 'file', '\0': 'file', '7': 'file', '1': 'hardlink', '2': 'symlink', '5': 'dir', '3': 'char', '4': 'block', '6': 'fifo' };

async function untar(blob, mediaType) {
  if (/tar\+gzip$|tar\.gzip$|\.gzip$/.test(mediaType) || mediaType.endsWith('rootfs.diff.tar.gzip')) return gunzip(blob);
  if (/tar\+zstd$/.test(mediaType)) {
    if (!zstd) throw new Error('this Node has no zstd: use Node 22.15 or later');
    return zstd(blob);
  }
  if (/\.tar$|layer\.v1\.tar$/.test(mediaType)) return blob;
  throw new Error(`layer media type ${mediaType} is not one this tool reads`);
}

const text = (buf, start, length) => {
  const raw = buf.subarray(start, start + length);
  const end = raw.indexOf(0);
  return raw.subarray(0, end === -1 ? raw.length : end).toString('utf8');
};
const octal = (buf, start, length) => parseInt(text(buf, start, length).trim() || '0', 8);

function paxRecords(data) {
  const out = {};
  let at = 0;
  while (at < data.length) {
    const space = data.indexOf(0x20, at);
    if (space === -1) break;
    const length = parseInt(data.subarray(at, space).toString(), 10);
    if (!(length > 0)) break;
    const record = data.subarray(space + 1, at + length - 1).toString('utf8');
    const eq = record.indexOf('=');
    out[record.slice(0, eq)] = record.slice(eq + 1);
    at += length;
  }
  return out;
}

const clean = (path) => path.replace(/^\.\//, '').replace(/^\/+/, '').replace(/\/+$/, '');

/** Reads one layer blob. Returns { diffId, entries: [{ path, type, mode, size, link?, sha256?, data? }] }. */
export async function readLayer(blob, mediaType, { keep = () => false, md5 = false } = {}) {
  const tar = await untar(blob, mediaType);
  const diffId = `sha256:${crypto.createHash('sha256').update(tar).digest('hex')}`;
  const entries = [];
  let at = 0;
  let pax = {};
  let longName;
  let longLink;
  while (at + 512 <= tar.length) {
    const block = tar.subarray(at, at + 512);
    if (block.every((b) => b === 0)) break;
    const size = octal(block, 124, 12);
    const flag = String.fromCharCode(block[156]);
    const dataStart = at + 512;
    const data = tar.subarray(dataStart, dataStart + size);
    at = dataStart + Math.ceil(size / 512) * 512;
    if (flag === 'x') { pax = paxRecords(data); continue; }
    if (flag === 'g') continue;
    if (flag === 'L') { longName = text(data, 0, data.length); continue; }
    if (flag === 'K') { longLink = text(data, 0, data.length); continue; }
    const prefix = text(block, 345, 155);
    const name = pax.path ?? longName ?? (prefix ? `${prefix}/${text(block, 0, 100)}` : text(block, 0, 100));
    const link = pax.linkpath ?? longLink ?? text(block, 157, 100);
    pax = {};
    longName = undefined;
    longLink = undefined;
    let path = clean(name);
    let type = KINDS[flag] ?? `other(${flag})`;
    const base = path.split('/').pop();
    if (base === '.wh..wh..opq') {
      path = path.split('/').slice(0, -1).join('/');
      type = 'opaque';
    } else if (base.startsWith('.wh.')) {
      path = [...path.split('/').slice(0, -1), base.slice(4)].join('/');
      type = 'whiteout';
    }
    const entry = { path, type, mode: octal(block, 100, 8) & 0o7777, size };
    if (type === 'symlink' || type === 'hardlink') entry.link = link;
    if (type === 'file') {
      entry.sha256 = crypto.createHash('sha256').update(data).digest('hex');
      if (md5) entry.md5 = crypto.createHash('md5').update(data).digest('hex');
      if (keep(path)) entry.data = Buffer.from(data);
    }
    if (path !== '') entries.push(entry);
  }
  return { diffId, entries };
}
