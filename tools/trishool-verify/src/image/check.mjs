// The image check: is this image what its Dockerfile at this commit builds, and nothing else?
//
//  1. Base: the image's first layers are the pinned base image's layers, by diff id.
//  2. History: each of our layers lines up with the Dockerfile instruction that made it.
//  3. Config: environment, user, workdir, entrypoint, cmd, ports and labels are the base's plus
//     what the Dockerfile sets, nothing more.
//  4. Files: every file in our layers is either byte-equal (sha256) to the repo file the COPY
//     names, or explained by a rule for the RUN that made it (bytecode of a checked source, a
//     package's own file list, the patched vLLM file re-made here, ...). Anything else is
//     "unexplained", and fails. A file explained but not byte-compared says so.

import crypto from 'node:crypto';
import { readLayer } from './tar.mjs';
import { parseDockerfile, finalStage, expectedConfig, substitute } from './dockerfile.mjs';
import { runRules } from './rules.mjs';

const DOCKERFILES = {
  'trishool-engine': 'image/engine.Dockerfile',
  'trishool-agent': 'image/agent.Dockerfile',
  'trishool-training': 'image/training.Dockerfile',
  'trishool-box': 'image/box.Dockerfile',
};

/** Which Dockerfile builds an image, from its repository name. */
export function dockerfileFor(ref) {
  const name = ref.split('@')[0].split(':')[0].split('/').pop();
  return DOCKERFILES[name];
}

const norm = (s) => s.replace(/\s+/g, ' ').trim();

/** BuildKit's history text for a RUN: `RUN |n A=b /bin/sh -c <command> # buildkit`. */
function historyCommand(createdBy) {
  const text = createdBy.replace(/ # buildkit$/, '');
  const shell = text.indexOf('/bin/sh -c ');
  if (shell !== -1) return text.slice(shell + '/bin/sh -c '.length);
  return text.replace(/^RUN\s+/, '');
}

function historyMatches(ins, entry, vars) {
  const by = entry.created_by ?? '';
  const op = by.split(/\s+/)[0];
  if (op !== ins.op) return false;
  if (ins.op === 'RUN') return norm(historyCommand(by)) === norm(ins.command);
  if (ins.op === 'COPY' || ins.op === 'ADD') {
    const body = by.replace(/ # buildkit$/, '').slice(op.length).trim();
    return norm(body).endsWith(norm(substitute([...ins.sources, ins.dest].join(' '), vars)));
  }
  if (ins.op === 'WORKDIR' || ins.op === 'USER') return norm(by.slice(op.length)) === norm(substitute(ins.text, vars));
  return true;
}

const parentDirs = (path) => {
  const out = [];
  const parts = path.split('/');
  for (let i = 1; i < parts.length; i += 1) out.push(parts.slice(0, i).join('/'));
  return out;
};
const abs = (p) => `/${p.replace(/^\/+/, '')}`;

/** COPY sources at the commit → { '<image path>': '<repo path>' }; honours .dockerignore. */
async function copyTargets(ins, workdir, source, commit, ignore) {
  const targets = {};
  let dest = ins.dest.startsWith('/') ? ins.dest : `${workdir.replace(/\/$/, '')}/${ins.dest}`;
  const intoDir = dest.endsWith('/') || ins.sources.length > 1;
  dest = dest.replace(/\/+$/, '').replace(/\/\.\//g, '/').replace(/\/\.$/, '');
  for (const src of ins.sources) {
    const path = src.replace(/^\.\//, '').replace(/\/+$/, '');
    const asFile = await source.file(commit, path);
    if (asFile !== undefined) {
      if (!ignore(path)) targets[(intoDir ? `${dest}/${path.split('/').pop()}` : dest).replace(/^\//, '')] = path;
      continue;
    }
    for (const file of await source.list(commit, path)) {
      if (ignore(file)) continue;
      targets[`${dest}/${file.slice(path.length + 1)}`.replace(/^\//, '')] = file;
    }
  }
  return targets;
}

/** .dockerignore patterns → a test on a repo path. */
export function ignoreTest(text) {
  const rules = (text ?? '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'))
    .map((l) => {
      const negate = l.startsWith('!');
      const pattern = (negate ? l.slice(1) : l).replace(/^\/+/, '').replace(/\/+$/, '');
      const re = pattern
        .split('/')
        .map((part) => (part === '**' ? '(?:.*/)?' : `${part.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '[^/]*').replace(/\?/g, '[^/]')}/`))
        .join('')
        .replace(/\(\?:\.\*\/\)\?$/, '.*/')
        .replace(/\/$/, '');
      return { negate, re: new RegExp(`^${re}(?:/.*)?$`) };
    });
  return (path) => {
    let ignored = false;
    for (const rule of rules) if (rule.re.test(path)) ignored = !rule.negate;
    return ignored;
  };
}

// Our release builds add these two labels on the command line (not in the Dockerfile); they are
// accepted only when they name the commit being compared and this repository.
const BUILD_LABELS = { 'org.opencontainers.image.revision': 'commit', 'org.opencontainers.image.source': 'repo' };
export const REPO_URL = 'https://github.com/TrishoolAI/trishool-miner';

function compareConfig(want, got, commit) {
  const problems = [];
  const buildLabel = (k, v) =>
    (BUILD_LABELS[k] === 'commit' && v.length >= 7 && commit.startsWith(v)) || (BUILD_LABELS[k] === 'repo' && v === REPO_URL);
  const env = (list) => new Map((list ?? []).map((e) => [e.slice(0, e.indexOf('=')), e.slice(e.indexOf('=') + 1)]));
  const wantEnv = env(want.Env);
  const gotEnv = env(got.Env);
  for (const [k, v] of gotEnv) {
    if (!wantEnv.has(k)) problems.push(`config: environment ${k} is set in the image but not by the base or the Dockerfile`);
    else if (wantEnv.get(k) !== v) problems.push(`config: environment ${k}=${v} but the Dockerfile gives ${wantEnv.get(k)}`);
  }
  for (const k of wantEnv.keys()) if (!gotEnv.has(k)) problems.push(`config: environment ${k} is missing`);
  const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
  const empty = (v) => v === undefined || v === null || v === '' || (Array.isArray(v) && v.length === 0) || (typeof v === 'object' && Object.keys(v).length === 0);
  for (const key of ['User', 'WorkingDir', 'Entrypoint', 'Cmd']) {
    if (!(same(want[key], got[key]) || (empty(want[key]) && empty(got[key])))) {
      problems.push(`config: ${key} is ${JSON.stringify(got[key] ?? null)}, the Dockerfile gives ${JSON.stringify(want[key] ?? null)}`);
    }
  }
  for (const key of ['ExposedPorts', 'Labels']) {
    const w = want[key] ?? {};
    const g = got[key] ?? {};
    for (const k of Object.keys(g)) if ((!(k in w) || (key === 'Labels' && w[k] !== g[k])) && !(key === 'Labels' && buildLabel(k, g[k]))) problems.push(`config: ${key} ${k} is not from the base or the Dockerfile`);
  }
  for (const key of ['Volumes', 'Healthcheck', 'Shell', 'StopSignal', 'OnBuild']) {
    if (!empty(got[key]) && !same(got[key], want[key])) problems.push(`config: ${key} ${JSON.stringify(got[key])} is not from the Dockerfile`);
  }
  return problems;
}

/**
 * Check one image. Options: ref (pinned by digest), commit, dockerfile (repo path; default from the
 * image name), buildArgs, registry, source, python (path, for re-making the vLLM patch), fetch
 * (for vLLM's public source), log.
 */
export async function checkImage(options) {
  const { ref, registry, source, buildArgs = {}, log = () => {} } = options;
  const result = { image: ref, status: 'fail', problems: [], notes: [], layers: [] };
  try {
    await check(options, result);
  } catch (error) {
    result.problems.push(`could not check: ${error.message}`);
  }
  const anyUnexplained = result.layers.some((l) => l.counts.unexplained + l.counts.differs + l.counts.missing > 0);
  result.status = result.problems.length === 0 && !anyUnexplained ? 'pass' : 'fail';
  return result;

  async function check({ commit, dockerfile, python, fetch, commitSource }, out) {
    log(`image ${ref}: manifest`);
    const image = await registry.image(ref);
    out.digest = image.digest;
    out.platform_manifest = image.manifestDigest;
    const named = await commitOf(commit, commitSource, image, registry);
    if (!named) {
      out.problems.push('no commit for this image: no build record, no revision label, no tag naming one; pass --commit');
      return;
    }
    const commitFull = await source.resolve(named.commit);
    out.commit = commitFull;
    out.commit_source = named.from;
    const dockerfilePath = dockerfile ?? dockerfileFor(ref);
    if (!dockerfilePath) throw new Error(`no Dockerfile known for ${ref}; pass one`);
    out.dockerfile = dockerfilePath;
    const text = await source.file(commitFull, dockerfilePath);
    if (text === undefined) throw new Error(`${dockerfilePath} is not in commit ${commitFull}`);
    const stage = finalStage(parseDockerfile(text.toString('utf8')), buildArgs);
    const ignore = ignoreTest((await source.file(commitFull, '.dockerignore'))?.toString('utf8'));

    if (!/@sha256:[0-9a-f]{64}$/.test(stage.from)) {
      out.problems.push(`base ${stage.from} is not pinned by digest: pass the base as a build arg (see the Dockerfile's ARG)`);
      return;
    }
    log(`image ${ref}: base ${stage.from}`);
    const base = await registry.image(stage.from);
    const baseIds = base.config.rootfs.diff_ids;
    const ids = image.config.rootfs.diff_ids;
    const same = baseIds.every((id, i) => ids[i] === id);
    out.base = { ref: stage.from, platform_manifest: base.manifestDigest, layers: baseIds.length, same };
    if (!same) {
      out.problems.push(`base: the first ${baseIds.length} layers are not ${stage.from}'s layers`);
      return;
    }

    // History: ours is what follows the base's; one entry per instruction, in order.
    const ours = (image.config.history ?? []).slice((base.config.history ?? []).length);
    const instructions = stage.instructions;
    if (ours.length !== instructions.length) {
      out.problems.push(`history: ${ours.length} steps after the base, the Dockerfile has ${instructions.length}`);
    }
    const layerSteps = [];
    for (let i = 0; i < Math.min(ours.length, instructions.length); i += 1) {
      if (!historyMatches(instructions[i], ours[i], stage.vars)) {
        out.problems.push(`history: step ${i + 1} is "${(ours[i].created_by ?? '').slice(0, 160)}", the Dockerfile has "${instructions[i].raw.slice(0, 160)}"`);
      }
      if (!ours[i].empty_layer) layerSteps.push(instructions[i]);
    }
    const ourLayers = image.manifest.layers.slice(baseIds.length);
    if (ourLayers.length !== layerSteps.length) {
      out.problems.push(`layers: ${ourLayers.length} after the base, the history gives ${layerSteps.length}`);
      return;
    }

    const want = expectedConfig(stage, base.config.config ?? {});
    out.problems.push(...compareConfig(want, image.config.config ?? {}, commitFull));
    out.config = { User: image.config.config?.User ?? '', WorkingDir: image.config.config?.WorkingDir ?? '', Entrypoint: image.config.config?.Entrypoint ?? null, Cmd: image.config.config?.Cmd ?? null };

    // Files, layer by layer. The image-wide view lets a rule find a file an earlier layer added.
    const seen = new Map();
    let workdir = base.config.config?.WorkingDir || '/';
    const vars = { ...stage.vars };
    let layerIndex = 0;
    const context = { source, commit: commitFull, stage, base, image, python, fetch, registry, seen, notes: out.notes, packages: [] };
    for (let i = 0; i < Math.min(ours.length, instructions.length); i += 1) {
      const ins = instructions[i];
      if (ins.op === 'ARG') for (const [k, v] of ins.pairs) vars[k] = stage.buildArgs[k] ?? v ?? '';
      if (ins.op === 'WORKDIR') workdir = substitute(ins.text, vars).startsWith('/') ? substitute(ins.text, vars) : `${workdir}/${ins.text}`;
      if (ours[i].empty_layer) continue;
      const descriptor = ourLayers[layerIndex];
      const index = baseIds.length + layerIndex;
      layerIndex += 1;
      log(`image ${ref}: layer ${index} (${ins.op}, ${descriptor.size} bytes)`);
      const blob = await registry.blob(image, descriptor.digest);
      const layer = await readLayer(blob, descriptor.mediaType, { keep: (p) => keepBytes(p), md5: ins.op === 'RUN' });
      const entry = { index, digest: descriptor.digest, instruction: norm(ins.raw).slice(0, 200), counts: { same: 0, explained: 0, differs: 0, missing: 0, unexplained: 0 }, explained: [], findings: [] };
      if (layer.diffId !== ids[index]) {
        out.problems.push(`layer ${index}: its contents hash to ${layer.diffId}, the config says ${ids[index]}`);
      }
      const items = [];
      if (ins.op === 'COPY' && ins.from === undefined) {
        const targets = await copyTargets(ins, workdir, source, commitFull, ignore);
        const parents = new Set(Object.keys(targets).flatMap(parentDirs));
        for (const e of layer.entries) {
          const repoPath = targets[e.path];
          if (repoPath !== undefined && e.type === 'file') {
            const repo = await source.file(commitFull, repoPath);
            const sha = crypto.createHash('sha256').update(repo).digest('hex');
            if (sha !== e.sha256) items.push({ path: e.path, verdict: 'differs', why: `not ${repoPath} at ${commitFull.slice(0, 12)}` });
            else if (ins.chmod && (e.mode & 0o7777) !== parseInt(ins.chmod, 8)) items.push({ path: e.path, verdict: 'differs', why: `mode ${e.mode.toString(8)}, the Dockerfile gives ${ins.chmod}` });
            else items.push({ path: e.path, verdict: 'same', why: repoPath });
          } else if (e.type === 'dir' && (parents.has(e.path) || targets[e.path] !== undefined)) {
            items.push({ path: e.path, verdict: 'explained', why: 'directory the COPY writes into' });
          } else {
            items.push({ path: e.path, verdict: 'unexplained', why: `${e.type} the COPY does not name` });
          }
        }
        const present = new Set(layer.entries.map((e) => e.path));
        for (const [path, repoPath] of Object.entries(targets)) {
          if (!present.has(path)) items.push({ path, verdict: 'missing', why: `${repoPath} at ${commitFull.slice(0, 12)} is not in the layer` });
        }
      } else if (ins.op === 'WORKDIR') {
        const dir = workdir.replace(/^\/+/, '').replace(/\/+$/, '');
        for (const e of layer.entries) {
          const ok = e.type === 'dir' && (e.path === dir || dir.startsWith(`${e.path}/`));
          items.push({ path: e.path, verdict: ok ? 'explained' : 'unexplained', why: ok ? `WORKDIR ${abs(dir)}` : 'not the WORKDIR' });
        }
      } else if (ins.op === 'RUN') {
        const mountSizes = new Map();
        for (const m of ins.mounts ?? []) {
          const file = m.source ? await source.file(commitFull, m.source) : undefined;
          if (file !== undefined) mountSizes.set(m.source, file.length);
        }
        items.push(...(await runRules(ins, layer, { ...context, vars, workdir, mountSizes })));
      } else {
        for (const e of layer.entries) items.push({ path: e.path, verdict: 'unexplained', why: `${ins.op} is not a step this tool checks` });
      }
      for (const e of layer.entries) seen.set(e.path, e);
      for (const item of items) {
        entry.counts[item.verdict] += 1;
        if (item.verdict === 'explained') entry.explained.push(item);
        else if (item.verdict !== 'same') {
          entry.findings.push(item);
          out.problems.push(`layer ${index} ${abs(item.path)}: ${item.verdict} (${item.why})`);
        }
      }
      entry.explained = groupExplained(entry.explained);
      out.layers.push(entry);
    }
    if (context.packages.length) out.packages = context.packages;
  }
}

/** Which commit to compare against: given, the image's revision label, or a tag naming one. */
async function commitOf(commit, commitSource, image, registry) {
  if (commit) return { commit, from: commitSource ?? 'given' };
  const label = image.config.config?.Labels?.['org.opencontainers.image.revision'];
  if (label && /^[0-9a-f]{7,40}$/.test(label)) return { commit: label, from: 'the image\'s revision label (a hint: the file comparison is the proof)' };
  const tags = await registry.tagsOf(image.ref, image.digest).catch(() => []);
  for (const tag of tags) {
    const m = /(?:^|-)([0-9a-f]{7,40})(?:-|$)/.exec(tag);
    if (m) return { commit: m[1], from: `the tag ${tag} (a hint: the file comparison is the proof)` };
  }
  return undefined;
}

// Bytes the rules need to read (all small): bytecode headers, dpkg and Python package records,
// account files, the patched vLLM file, sshd configs.
function keepBytes(path) {
  return (
    path.endsWith('.pyc') ||
    /^var\/lib\/dpkg\/(status|info\/[^/]+\.(list|md5sums|conffiles))$/.test(path) ||
    /\.dist-info\/(RECORD|METADATA)$/.test(path) ||
    /^etc\/(passwd|group|shadow|gshadow)$/.test(path) ||
    /example_hidden_states_connector\.py$/.test(path) ||
    /^(etc\/ssh\/sshd_config|usr\/share\/openssh\/sshd_config)$/.test(path)
  );
}

/** Explained items grouped by reason: { why, count, examples }. */
function groupExplained(items) {
  const groups = new Map();
  for (const item of items) {
    const g = groups.get(item.why) ?? { why: item.why, count: 0, examples: [] };
    g.count += 1;
    if (g.examples.length < 3) g.examples.push(abs(item.path));
    groups.set(item.why, g);
  }
  return [...groups.values()];
}
