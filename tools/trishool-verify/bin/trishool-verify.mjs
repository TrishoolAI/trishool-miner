#!/usr/bin/env node
// trishool-verify: check a Trishool box yourself, in one verdict. Two forms:
//   trishool-verify <gateway-url> <model> --key-file <path> [--gpu fresh] [--accept-compose <hash>]…
//   trishool-verify <gateway-url> <model> --report <saved.json> --nonce <hex> [--gpu fresh] …
//   trishool-verify image <image@sha256:…> [--commit <sha>] [--build-arg K=V]…
// Exit 0 only when every check that ran passed; 1 otherwise; 2 on a usage error. The API key is
// read from a file and never printed. --json writes the full result (hashes and ids, never
// prompt or answer text); "-" prints it instead of the table.

import { readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { verifyBox, imageDetail } from '../src/verify.mjs';
import { checkImage } from '../src/image/check.mjs';
import { createRegistry } from '../src/image/registry.mjs';
import { gitSource, githubSource } from '../src/image/source.mjs';

const USAGE = `usage:
  trishool-verify <gateway-url> <model> --key-file <path> [--gpu fresh] [--accept-compose <hash>]…
                  [--no-images] [--commit <sha>] [--github | --repo <dir>] [--python <path>] [--json <file|->]
  trishool-verify <gateway-url> <model> --report <saved-report.json> --nonce <hex it was fetched with> [same options]
  trishool-verify image <registry/repo@sha256:…> [--commit <sha>] [--build-arg K=V]… [--dockerfile <path>]
                  [--github | --repo <dir>] [--python <path>] [--json <file|->]`;

let parsed;
try {
  parsed = parseArgs({
    allowPositionals: true,
    options: {
      'key-file': { type: 'string' },
      report: { type: 'string' },
      nonce: { type: 'string' },
      'accept-compose': { type: 'string', multiple: true, default: [] },
      gpu: { type: 'string' },
      'no-images': { type: 'boolean', default: false },
      commit: { type: 'string' },
      'build-arg': { type: 'string', multiple: true, default: [] },
      dockerfile: { type: 'string' },
      github: { type: 'boolean', default: false },
      repo: { type: 'string' },
      python: { type: 'string' },
      json: { type: 'string' },
      quiet: { type: 'boolean', default: false },
    },
  });
} catch (error) {
  console.error(`${error.message}\n${USAGE}`);
  process.exit(2);
}
const { values, positionals } = parsed;
const log = values.quiet || values.json === '-' ? () => {} : (m) => console.error(`  … ${m}`);

function source() {
  if (values.github) return githubSource();
  const dir = values.repo ?? fileURLToPath(new URL('../../..', import.meta.url));
  try {
    execFileSync('git', ['-C', dir, 'rev-parse', '--git-dir'], { stdio: 'ignore' });
    return gitSource(dir);
  } catch {
    return githubSource();
  }
}

const imageOptions = { registry: createRegistry(), source: source(), python: values.python };
const show = (l) => `${String(l.status).toUpperCase().padEnd(4)} ${l.id.padEnd(24)} ${l.title}${l.detail ? `\n     ${' '.repeat(24)} ${l.detail}` : ''}`;

let result;
let verified;
if (positionals[0] === 'image') {
  const ref = positionals[1];
  if (!ref || !/@sha256:[0-9a-f]{64}$/.test(ref)) {
    console.error(`the image must be pinned by digest\n${USAGE}`);
    process.exit(2);
  }
  const buildArgs = Object.fromEntries(values['build-arg'].map((a) => [a.slice(0, a.indexOf('=')), a.slice(a.indexOf('=') + 1)]));
  result = await checkImage({ ref, commit: values.commit, commitSource: values.commit ? 'given (--commit)' : undefined, buildArgs, dockerfile: values.dockerfile, ...imageOptions, log });
  verified = result.status === 'pass';
  if (values.json !== '-') {
    console.log(show({ id: `image:${ref.split('@')[0].split('/').pop()}`, title: ref, status: result.status, detail: imageDetail(result) }));
    for (const p of result.problems) console.log(`     ! ${p}`);
    for (const n of result.notes) console.log(`     note: ${n}`);
    console.log(`VERDICT: ${verified ? 'IMAGE MATCHES ITS SOURCE' : 'IMAGE NOT VERIFIED'}`);
  }
} else {
  const [gateway, model] = positionals;
  if (!gateway || !model || !(values['key-file'] || values.report)) {
    console.error(USAGE);
    process.exit(2);
  }
  if (values.gpu !== undefined && values.gpu !== 'fresh') {
    console.error('--gpu takes one value: fresh');
    process.exit(2);
  }
  result = await verifyBox({
    gateway, model,
    apiKey: values['key-file'] ? readFileSync(values['key-file'], 'utf8').trim() : undefined,
    savedReport: values.report ? JSON.parse(readFileSync(values.report, 'utf8')) : undefined,
    nonce: values.nonce,
    acceptedComposeHashes: values['accept-compose'].map((h) => h.toLowerCase().replace(/^0x/, '')),
    gpu: values.gpu, images: !values['no-images'], commit: values.commit, imageOptions, log,
  });
  verified = result.verified;
  if (values.json !== '-') {
    console.log(`box ${result.server_id ?? '?'} · model ${model} · ${result.gateway} · our nonce ${result.nonce?.slice(0, 16)}…`);
    for (const l of result.lines) console.log(show(l));
    for (const image of result.images) for (const p of image.problems) console.log(`     ! ${image.image.split('/').pop().slice(0, 40)}: ${p}`);
    for (const n of [...result.notes, ...result.images.flatMap((i) => i.notes ?? [])]) console.log(`     note: ${n}`);
    const what = result.saved_report ? (verified ? 'SAVED REPORT VERIFIED (the live channel check id-6.mlkem was not run)' : 'SAVED REPORT NOT VERIFIED') : verified ? 'VERIFIED' : 'NOT VERIFIED';
    console.log(`VERDICT: ${what}; id-5 (key custody) is not checked by any tool yet`);
  }
}
if (values.json === '-') console.log(JSON.stringify(result, null, 2));
else if (values.json) writeFileSync(values.json, `${JSON.stringify(result, null, 2)}\n`);
process.exit(verified ? 0 : 1);
