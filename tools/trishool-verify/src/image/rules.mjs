// What a RUN step may leave in its layer, and why. Each file is matched by the first rule that
// knows it: a Python package's own RECORD, a Debian package's file list and md5sums, bytecode of
// a source we checked, the vLLM file re-made with our patch, files the command itself names (rm,
// mkdir, useradd, pip uninstall), and the records a package manager or uv writes. A file no rule
// knows is "unexplained". A rule that explains without comparing bytes says so in its reason.

import crypto from 'node:crypto';
import { execFile } from 'node:child_process';
import { mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { substitute } from './dockerfile.mjs';

const run = promisify(execFile);
const abs = (p) => `/${p.replace(/^\/+/, '')}`;
const sha256 = (buf) => crypto.createHash('sha256').update(buf).digest('hex');

const PACKAGE_RECORDS = /^var\/(lib\/(dpkg|apt|ucf|systemd\/deb-systemd-helper-enabled)|cache\/(debconf|ldconfig)|log\/(apt|dpkg\.log))(\/|$)/;
const ACCOUNTS = /^etc\/(passwd|group|shadow|gshadow|subuid|subgid)-?$|^etc\/\.pwd\.lock$/;
const VENV_FILES = /^(pyvenv\.cfg|\.gitignore|CACHEDIR\.TAG|lib64|bin\/(activate.*|deactivate\.bat|pydoc\.bat|python[0-9.]*)|lib\/python[0-9.]+\/site-packages\/_virtualenv\.(py|pth))$/;
// Files a package's install script makes when missing (not in its file list).
const SCRIPT_FILES = { 'etc/hosts.allow': 'libwrap0', 'etc/hosts.deny': 'libwrap0' };
// Standard top-level directories: a step that writes and deletes a temporary file under one leaves
// the bare directory in its layer.
const TOP_DIRS = /^(etc|tmp|root|var|usr|opt|run|home|srv|data|app)$/;
const BYTECODE = /^(.*)\/__pycache__\/([^/.]+)\.cpython-\d+(\.opt-\d)?\.pyc$/;
const PATCHED = /(dist|site)-packages\/(vllm\/distributed\/kv_transfer\/kv_connector\/v1\/example_hidden_states_connector\.py)$/;

/** Shell words of `rm` targets in a command: `rm -rf a b && …` → ['a', 'b']. */
export function rmTargets(command) {
  const out = [];
  for (const part of command.split(/&&|;|\|\|/)) {
    const words = part.trim().split(/\s+/);
    if (words[0] !== 'rm') continue;
    for (const w of words.slice(1)) if (!w.startsWith('-')) out.push(w);
  }
  return out;
}

const globTest = (pattern) => new RegExp(`^${pattern.replace(/^\/+/, '').replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[^/]*')}(/.*)?$`);

function bytecodeHeader(data) {
  if (!data || data.length < 16) return undefined;
  const flags = data.readUInt32LE(4);
  return flags === 0 ? { kind: 'timestamp', size: data.readUInt32LE(12) } : { kind: 'hash' };
}

/** Python packages in this layer: image path → { package, version, sha256|null }. */
function pythonRecords(layer) {
  const files = new Map();
  const packages = [];
  for (const e of layer.entries) {
    const m = /^(.*)\/([^/]+)-([^/-]+)\.dist-info\/RECORD$/.exec(e.path);
    if (!m || !e.data) continue;
    const [, siteDir, name, version] = m;
    packages.push({ name, version, siteDir });
    for (const line of e.data.toString('utf8').split('\n')) {
      if (!line.trim()) continue;
      const [rel, hash] = line.split(',');
      const parts = `${siteDir}/${rel}`.split('/');
      const resolved = [];
      for (const p of parts) {
        if (p === '..') resolved.pop();
        else if (p !== '.' && p !== '') resolved.push(p);
      }
      const digest = hash?.startsWith('sha256=') ? Buffer.from(hash.slice(7), 'base64url').toString('hex') : null;
      files.set(resolved.join('/'), { package: name, version, sha256: digest });
    }
  }
  return { files, packages };
}

/** dpkg data for packages this layer installed: their file lists, md5sums, conffiles, versions. */
function debianRecords(layer) {
  const byPath = Object.fromEntries(layer.entries.filter((e) => e.data).map((e) => [e.path, e.data.toString('utf8')]));
  const status = new Map();
  for (const block of (byPath['var/lib/dpkg/status'] ?? '').split('\n\n')) {
    const field = (name) => new RegExp(`^${name}: (.*)$`, 'm').exec(block)?.[1];
    const pkg = field('Package');
    if (!pkg) continue;
    const conffiles = new Map();
    const cf = /^Conffiles:\n((?: .*\n?)*)/m.exec(block)?.[1] ?? '';
    for (const line of cf.split('\n')) {
      const [path, md5] = line.trim().split(/\s+/);
      if (path) conffiles.set(path.replace(/^\//, ''), md5);
    }
    status.set(`${pkg}:${field('Architecture')}`, { version: field('Version'), arch: field('Architecture'), conffiles, pkg });
    status.set(pkg, status.get(`${pkg}:${field('Architecture')}`));
  }
  const owner = new Map();
  const packages = [];
  for (const [path, text] of Object.entries(byPath)) {
    const m = /^var\/lib\/dpkg\/info\/([^/]+)\.list$/.exec(path);
    if (!m) continue;
    const info = status.get(m[1]) ?? status.get(m[1].split(':')[0]) ?? { version: 'unknown', arch: '', conffiles: new Map(), pkg: m[1] };
    packages.push({ name: info.pkg, version: info.version, architecture: info.arch });
    const md5 = new Map();
    for (const line of (byPath[`var/lib/dpkg/info/${m[1]}.md5sums`] ?? '').split('\n')) {
      const [sum, file] = line.trim().split(/\s+/);
      if (file) md5.set(file.replace(/^\//, ''), sum);
    }
    for (const line of text.split('\n')) {
      const file = line.trim().replace(/^\/+/, '');
      if (!file || file === '.') continue;
      owner.set(file, { pkg: info.pkg, version: info.version, md5: md5.get(file) ?? info.conffiles.get(file) });
    }
  }
  return { owner, packages };
}

/** uv.lock at the commit → Map(normalised name → version). */
function lockVersions(text) {
  const versions = new Map();
  for (const block of (text ?? '').split('[[package]]').slice(1)) {
    const name = /^name = "([^"]+)"/m.exec(block)?.[1];
    const version = /^version = "([^"]+)"/m.exec(block)?.[1];
    if (name) versions.set(name.toLowerCase().replace(/[-_.]+/g, '_'), version);
  }
  return versions;
}

async function patchedConnector(path, ctx, patchSource) {
  const revision = ctx.base.config.config?.Labels?.['org.opencontainers.image.revision'];
  const relative = PATCHED.exec(path)[2];
  if (!revision) return { why: 'the base image names no source revision, so the original file cannot be fetched' };
  const url = `https://raw.githubusercontent.com/vllm-project/vllm/${revision}/${relative}`;
  const answer = await (ctx.fetch ?? globalThis.fetch)(url, { signal: AbortSignal.timeout(60_000) });
  if (!answer.ok) return { why: `vLLM's source at ${revision.slice(0, 12)} answered HTTP ${answer.status}` };
  const original = Buffer.from(await answer.arrayBuffer());
  const script = await ctx.source.file(ctx.commit, patchSource);
  const dir = await mkdtemp(join(tmpdir(), 'trishool-verify-'));
  try {
    await writeFile(join(dir, 'patch.py'), script);
    await writeFile(join(dir, 'connector.py'), original);
    await run(ctx.python ?? 'python3', ['-I', join(dir, 'patch.py'), join(dir, 'connector.py')], { timeout: 60_000 });
    return { sha256: sha256(await readFile(join(dir, 'connector.py'))), revision };
  } catch (error) {
    return { why: `could not run ${patchSource} with ${ctx.python ?? 'python3'}: ${error.code ?? error.message}` };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Classify every entry of a RUN layer. Returns [{ path, verdict, why }]. */
export async function runRules(ins, layer, ctx) {
  const command = substitute(ins.command, ctx.vars);
  const items = [];
  const present = new Map(layer.entries.map((e) => [e.path, e]));
  const parents = new Set();
  for (const e of layer.entries) {
    const parts = e.path.split('/');
    for (let i = 1; i < parts.length; i += 1) parents.add(parts.slice(0, i).join('/'));
  }
  const removed = rmTargets(command).map(globTest);
  const uninstalled = [...command.matchAll(/pip uninstall -y ([\w.-]+)/g)].map((m) => m[1]);
  const mounts = new Map((ins.mounts ?? []).map((m) => [m.target?.replace(/^\/+/, ''), m.source]));
  const python = pythonRecords(layer);
  const debian = /apt-get install/.test(command) ? debianRecords(layer) : { owner: new Map(), packages: [] };
  ctx.packages.push(...debian.packages.map((p) => ({ ...p, source: 'Debian/Ubuntu package (dpkg records in the layer)', note: 'name and version only: how the distribution compiled it is not checked' })));
  const lock = /uv sync/.test(command) ? lockVersions((await ctx.source.file(ctx.commit, 'uv.lock'))?.toString('utf8')) : undefined;
  const venvRoot = /uv sync/.test(command) ? (ctx.stage.vars.UV_PROJECT_ENVIRONMENT ?? envOf(ctx, 'UV_PROJECT_ENVIRONMENT'))?.replace(/^\/+/, '') : undefined;
  const ownPackage = 'trishool_miner';

  // Package versions against the lock (uv sync) or the pinned version in the command (pip install).
  const problems = [];
  for (const pkg of python.packages) {
    const key = pkg.name.toLowerCase().replace(/[-_.]+/g, '_');
    if (lock) {
      if (!lock.has(key)) problems.push({ path: `${pkg.siteDir}/${pkg.name}-${pkg.version}.dist-info`, verdict: 'unexplained', why: `${pkg.name} is not in uv.lock` });
      else if (lock.get(key) !== pkg.version) problems.push({ path: `${pkg.siteDir}/${pkg.name}-${pkg.version}.dist-info`, verdict: 'differs', why: `uv.lock pins ${pkg.name} ${lock.get(key)}` });
    } else if (/pip install/.test(command) && !new RegExp(`${pkg.name.replace(/_/g, '[-_]')}==${pkg.version.replace(/\./g, '\\.')}`, 'i').test(command)) {
      problems.push({ path: `${pkg.siteDir}/${pkg.name}-${pkg.version}.dist-info`, verdict: 'differs', why: `the command does not pin ${pkg.name}==${pkg.version}` });
    }
  }

  const patchMount = (ins.mounts ?? []).find((m) => /patch_hidden_states_cpu\.py$/.test(m.source ?? ''));
  for (const e of layer.entries) {
    items.push(await classify(e));
  }
  items.push(...problems);
  items.push(...accountChecks(command, present));
  return items;

  async function classify(e) {
    const p = e.path;
    if (e.type === 'whiteout') {
      if (removed.some((re) => re.test(p))) return { path: p, verdict: 'explained', why: 'removed by an rm in this step' };
      if (uninstalled.some((name) => new RegExp(`(^|/)(${name}|${name}-[^/]+\\.dist-info|${name}x?)$`).test(p))) return { path: p, verdict: 'explained', why: `removed by pip uninstall ${uninstalled.join(' ')}` };
      return { path: p, verdict: 'unexplained', why: 'a removal this step does not ask for' };
    }
    if (e.type === 'opaque') return { path: p, verdict: 'unexplained', why: 'directory replaced wholesale (opaque)' };
    if (patchMount && PATCHED.test(p) && e.type === 'file') {
      const want = await patchedConnector(p, ctx, patchMount.source);
      if (want.sha256 === undefined) return { path: p, verdict: 'unexplained', why: want.why };
      return want.sha256 === e.sha256
        ? { path: p, verdict: 'same', why: `vLLM ${want.revision.slice(0, 12)}'s file with ${patchMount.source} applied` }
        : { path: p, verdict: 'differs', why: `not vLLM ${want.revision.slice(0, 12)}'s file with ${patchMount.source} applied` };
    }
    const record = python.files.get(p);
    if (record && (e.type === 'file' || e.type === 'symlink')) {
      if (record.package.toLowerCase() === ownPackage && p.includes(`/site-packages/${ownPackage}/`)) {
        const rel = p.slice(p.indexOf(`${ownPackage}/`));
        const repo = await ctx.source.file(ctx.commit, `src/${rel}`);
        if (repo === undefined) return { path: p, verdict: 'unexplained', why: `src/${rel} is not in the commit` };
        return sha256(repo) === e.sha256 ? { path: p, verdict: 'same', why: `src/${rel}` } : { path: p, verdict: 'differs', why: `not src/${rel} at the commit` };
      }
      if (record.sha256 === null) return { path: p, verdict: 'explained', why: `${record.package} ${record.version}: in its RECORD without a hash (RECORD itself or bytecode)` };
      if (e.type === 'file' && record.sha256 !== e.sha256) return { path: p, verdict: 'differs', why: `not the file ${record.package} ${record.version}'s RECORD lists` };
      return { path: p, verdict: 'explained', why: `${record.package} ${record.version}: matches its RECORD (the version is pinned; the wheel itself is not re-downloaded)` };
    }
    const owned = debian.owner.get(p);
    if (owned) {
      if (e.type === 'file' && owned.md5 && owned.md5 !== e.md5) return { path: p, verdict: 'differs', why: `not the file ${owned.pkg} ${owned.version} lists (md5)` };
      const how = e.type === 'file' ? (owned.md5 ? 'matches dpkg md5sums' : 'listed, no checksum') : `${e.type} in its file list`;
      return { path: p, verdict: 'explained', why: `Debian/Ubuntu package ${owned.pkg} ${owned.version}: ${how}` };
    }
    const earlier = ctx.seen.get(p);
    if (e.type === 'file' && earlier?.type === 'file' && earlier.sha256 === e.sha256) {
      return { path: p, verdict: 'explained', why: 'same bytes as the file an earlier layer of ours brought (re-recorded: its timestamp or mode changed)' };
    }
    const bc = BYTECODE.exec(p);
    if (bc && e.type === 'file') return bytecode(e, `${bc[1]}/${bc[2]}.py`);
    if (e.type === 'dir' && parents.has(p)) return { path: p, verdict: 'explained', why: 'directory holding files of this step' };
    if (e.type === 'dir' && new RegExp(`(^|\\s)${abs(p).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(\\s|$|/)`).test(command)) return { path: p, verdict: 'explained', why: 'directory the command makes' };
    if (e.type === 'dir' && TOP_DIRS.test(p)) return { path: p, verdict: 'explained', why: 'top-level directory re-recorded with no contents (its timestamp changed during the step)' };
    if (e.type === 'dir' && /^tmp\/torchinductor_[a-z0-9_]+$/.test(p) && /python3/.test(command)) return { path: p, verdict: 'explained', why: 'empty directory PyTorch makes when vLLM is imported' };
    if (venvRoot && p.startsWith(`${venvRoot}/`) && VENV_FILES.test(p.slice(venvRoot.length + 1))) return { path: p, verdict: 'explained', why: 'virtual environment files uv writes (not compared)' };
    if (/uv sync/.test(command) && /^tmp\/uv-[0-9a-f]+\.lock$/.test(p) && e.size === 0) {
      ctx.notes.push(`${abs(p)}: an empty lock file uv left in /tmp`);
      return { path: p, verdict: 'explained', why: 'empty lock file uv leaves in /tmp' };
    }
    if (debian.packages.length > 0) {
      if (PACKAGE_RECORDS.test(p)) return { path: p, verdict: 'explained', why: 'package manager records (dpkg, apt, debconf, ucf, ldconfig, systemd helper, logs; not compared)' };
      if (e.type === 'symlink' && /^etc\/rc[0-6S]\.d\//.test(p)) return { path: p, verdict: 'explained', why: 'service links a package install script makes' };
      if (e.type === 'symlink' && /^etc\/systemd\/system\//.test(p) && debian.owner.has(e.link.replace(/^\/+/, ''))) {
        return { path: p, verdict: 'explained', why: 'systemd links to a unit of an installed package (deb-systemd-helper)' };
      }
      const madeBy = SCRIPT_FILES[p];
      if (madeBy && debian.packages.some((pkg) => pkg.name === madeBy) && e.size < 4096) {
        return { path: p, verdict: 'explained', why: `made by ${madeBy}'s install script when missing (not compared)` };
      }
      if (p === 'etc/ld.so.cache') return { path: p, verdict: 'explained', why: 'ldconfig cache after the install (not compared)' };
      if (p === 'etc/ssh/sshd_config') {
        const template = present.get('usr/share/openssh/sshd_config');
        if (template && template.sha256 === e.sha256) return { path: p, verdict: 'explained', why: 'made by ucf from the package template /usr/share/openssh/sshd_config (identical)' };
      }
    }
    if (ACCOUNTS.test(p) && /useradd|groupadd|apt-get install/.test(command)) return { path: p, verdict: 'explained', why: 'account files written by useradd/groupadd or a package install script (accounts checked below)' };
    return { path: p, verdict: 'unexplained', why: `${e.type} no rule for this step explains` };
  }

  function bytecode(e, sourcePath) {
    const header = bytecodeHeader(e.data);
    const fromMount = mounts.get(sourcePath);
    const earlier = ctx.seen.get(sourcePath) ?? present.get(sourcePath);
    const size = earlier?.size ?? (fromMount !== undefined ? ctx.mountSizes?.get(fromMount) : undefined);
    const name = fromMount !== undefined ? `${abs(sourcePath)} (bind mount of ${fromMount})` : abs(sourcePath);
    if (header === undefined) return { path: e.path, verdict: 'unexplained', why: 'not Python bytecode' };
    if (size === undefined) return { path: e.path, verdict: 'unexplained', why: `bytecode of ${abs(sourcePath)}, which is not in the image or a mount of this step` };
    if (header.kind === 'timestamp' && header.size !== size) return { path: e.path, verdict: 'unexplained', why: `bytecode header names a ${header.size}-byte source, ${name} is ${size} bytes` };
    if (e.path.startsWith('tmp/')) ctx.notes.push(`${abs(e.path)}: Python bytecode a build-time check left in /tmp (explained, harmless, but the Dockerfile means to leave nothing)`);
    return { path: e.path, verdict: 'explained', why: `Python bytecode of ${name}; header source size matches, bytecode not compared` };
  }
}

function envOf(ctx, name) {
  const hit = (ctx.stage.instructions ?? []).flatMap((i) => (i.op === 'ENV' ? i.pairs : [])).find(([k]) => k === name);
  return hit?.[1];
}

/** `useradd --uid N … name`: the passwd line must say so. */
function accountChecks(command, present) {
  const out = [];
  const passwd = present.get('etc/passwd')?.data?.toString('utf8');
  for (const m of command.matchAll(/useradd\s+((?:--?[\w-]+(?:\s+[^-\s]\S*)?\s+)*)([a-z_][\w-]*)/g)) {
    const uid = /--uid\s+(\d+)/.exec(m[1])?.[1];
    const name = m[2];
    if (!passwd) {
      out.push({ path: 'etc/passwd', verdict: 'missing', why: `useradd ${name} ran but /etc/passwd is not in the layer` });
      continue;
    }
    const line = passwd.split('\n').find((l) => l.startsWith(`${name}:`));
    if (!line || (uid && line.split(':')[2] !== uid)) out.push({ path: 'etc/passwd', verdict: 'differs', why: `no ${name} account with uid ${uid}` });
  }
  return out;
}
