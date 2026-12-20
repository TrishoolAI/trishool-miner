// Builds small gzip tar layers in memory for the tests: regular files, directories, symlinks and
// overlay whiteouts, with a pax header for long names (as BuildKit writes them).

import zlib from 'node:zlib';
import crypto from 'node:crypto';

function header(name, { type = '0', size = 0, mode = 0o644, link = '' } = {}) {
  const block = Buffer.alloc(512);
  block.write(name.slice(0, 100), 0, 'utf8');
  block.write(`${mode.toString(8).padStart(7, '0')}\0`, 100);
  block.write('0000000\0', 108);
  block.write('0000000\0', 116);
  block.write(`${size.toString(8).padStart(11, '0')}\0`, 124);
  block.write('00000000000\0', 136);
  block.write('        ', 148);
  block.write(type, 156);
  block.write(link.slice(0, 100), 157);
  block.write('ustar\0', 257);
  block.write('00', 263);
  let sum = 0;
  for (const byte of block) sum += byte;
  block.write(`${sum.toString(8).padStart(6, '0')}\0 `, 148);
  return block;
}

const pad = (data) => Buffer.concat([data, Buffer.alloc((512 - (data.length % 512)) % 512)]);

function pax(name) {
  const record = (key, value) => {
    const body = ` ${key}=${value}\n`;
    let length = body.length + 1;
    while (`${length}${body}`.length !== length) length += 1;
    return `${length}${body}`;
  };
  const data = Buffer.from(record('path', name));
  return [header('PaxHeader', { type: 'x', size: data.length }), pad(data)];
}

/** entries: [{ path, data?, type?: 'file'|'dir'|'symlink', link?, mode? }] → gzip tar Buffer */
export function tarLayer(entries) {
  const parts = [];
  for (const entry of entries) {
    const type = entry.type ?? (entry.path.endsWith('/') ? 'dir' : 'file');
    const data = Buffer.from(entry.data ?? '');
    if (entry.path.length > 99) parts.push(...pax(entry.path));
    if (type === 'dir') parts.push(header(entry.path, { type: '5', mode: entry.mode ?? 0o755 }));
    else if (type === 'symlink') parts.push(header(entry.path, { type: '2', link: entry.link, mode: 0o777 }));
    else parts.push(header(entry.path, { type: '0', size: data.length, mode: entry.mode ?? 0o644 }), pad(data));
  }
  parts.push(Buffer.alloc(1024));
  const raw = Buffer.concat(parts);
  return { gz: zlib.gzipSync(raw), diffId: `sha256:${crypto.createHash('sha256').update(raw).digest('hex')}` };
}
