// Reads a Dockerfile the way BuildKit does for the instructions our images use: global ARGs, the
// final stage's FROM (build args applied), and each instruction with its flags (RUN --mount, COPY
// --from/--chmod/--chown). expectedConfig() is the image config the Dockerfile asks for, on top of
// its base image's config: Env, User, WorkingDir, Entrypoint, Cmd, ExposedPorts, Labels.

function logicalLines(text) {
  const lines = [];
  let current = '';
  for (const raw of text.split('\n')) {
    const trimmed = raw.trim();
    if (current === '' && (trimmed === '' || trimmed.startsWith('#'))) continue;
    if (current !== '' && trimmed.startsWith('#')) continue;
    if (raw.replace(/\s+$/, '').endsWith('\\')) {
      current += raw.replace(/\s+$/, '').slice(0, -1);
      continue;
    }
    current += raw;
    lines.push(current.trim());
    current = '';
  }
  if (current.trim() !== '') lines.push(current.trim());
  return lines;
}

/** `${A}`, `$A`, `${A:-x}` from vars; unknown names stay as written. */
export function substitute(text, vars) {
  return text.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)/g, (whole, a, _d, dflt, b) => {
    const name = a ?? b;
    if (vars[name] !== undefined && vars[name] !== '') return vars[name];
    if (dflt !== undefined) return dflt;
    return vars[name] ?? whole;
  });
}

function takeFlags(rest) {
  const flags = [];
  let text = rest;
  for (;;) {
    const m = /^--([a-z-]+)(=(\S+))?\s+/.exec(text);
    if (!m) break;
    flags.push({ name: m[1], value: m[3] ?? 'true' });
    text = text.slice(m[0].length);
  }
  return { flags, text };
}

function words(text) {
  const out = [];
  const re = /"((?:[^"\\]|\\.)*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(text))) out.push(m[1] ?? m[2] ?? m[3]);
  return out;
}

function execForm(text) {
  const t = text.trim();
  if (t.startsWith('[')) {
    try {
      return JSON.parse(t);
    } catch {
      /* shell form */
    }
  }
  return ['/bin/sh', '-c', t];
}

function keyValues(text) {
  const out = [];
  const parts = words(text);
  if (parts.length >= 2 && !parts[0].includes('=')) return [[parts[0], text.trim().slice(parts[0].length).trim()]];
  for (const part of parts) {
    const eq = part.indexOf('=');
    out.push(eq === -1 ? [part, undefined] : [part.slice(0, eq), part.slice(eq + 1)]);
  }
  return out;
}

function mountOf(value) {
  const mount = { type: 'bind' };
  for (const item of value.split(',')) {
    const [k, v] = item.split('=');
    mount[k === 'src' ? 'source' : k === 'dst' || k === 'destination' ? 'target' : k] = v;
  }
  return mount;
}

/** { globalArgs: {name: default}, stages: [{ name, fromRaw, instructions: [...] }] } */
export function parseDockerfile(text) {
  const globalArgs = {};
  const stages = [];
  for (const line of logicalLines(text)) {
    const m = /^([A-Za-z]+)\s*(.*)$/s.exec(line);
    const op = m[1].toUpperCase();
    const rest = m[2];
    if (op === 'FROM') {
      const { text: body } = takeFlags(`${rest} `);
      const [image, as, name] = words(body);
      stages.push({ fromRaw: image, name: as?.toUpperCase() === 'AS' ? name : undefined, instructions: [] });
      continue;
    }
    if (stages.length === 0) {
      if (op === 'ARG') for (const [k, v] of keyValues(rest)) globalArgs[k] = v;
      continue;
    }
    const { flags, text: body } = takeFlags(`${rest} `);
    const ins = { op, raw: line, flags, text: body.trim() };
    if (op === 'RUN') {
      ins.mounts = flags.filter((f) => f.name === 'mount').map((f) => mountOf(f.value));
      ins.command = body.trim();
    } else if (op === 'COPY' || op === 'ADD') {
      const parts = body.trim().startsWith('[') ? JSON.parse(body.trim()) : words(body);
      ins.sources = parts.slice(0, -1);
      ins.dest = parts.at(-1);
      for (const f of flags) {
        if (f.name === 'from') ins.from = f.value;
        if (f.name === 'chmod') ins.chmod = f.value;
        if (f.name === 'chown') ins.chown = f.value;
      }
    } else if (op === 'ENV' || op === 'ARG' || op === 'LABEL') {
      ins.pairs = keyValues(body);
    }
    stages.at(-1).instructions.push(ins);
  }
  return { globalArgs, stages };
}

/** The last stage, its FROM resolved with build args over global ARG defaults. */
export function finalStage(dockerfile, buildArgs = {}) {
  const stage = dockerfile.stages.at(-1);
  const vars = { ...dockerfile.globalArgs, ...buildArgs };
  return { ...stage, from: substitute(stage.fromRaw, vars), vars, buildArgs };
}

/** The config the final stage asks for on top of its base config. */
export function expectedConfig(stage, base = {}) {
  const env = new Map((base.Env ?? []).map((e) => [e.slice(0, e.indexOf('=')), e.slice(e.indexOf('=') + 1)]));
  const args = {};
  const want = {
    User: base.User ?? '',
    WorkingDir: base.WorkingDir ?? '',
    Entrypoint: base.Entrypoint ?? null,
    Cmd: base.Cmd ?? null,
    ExposedPorts: { ...(base.ExposedPorts ?? {}) },
    Labels: { ...(base.Labels ?? {}) },
  };
  const scope = () => ({ ...Object.fromEntries(env), ...args });
  for (const ins of stage.instructions) {
    if (ins.op === 'ARG') {
      for (const [k, v] of ins.pairs) {
        const given = stage.buildArgs[k] ?? stage.vars[k];
        args[k] = given !== undefined ? given : v !== undefined ? substitute(v, scope()) : '';
      }
    } else if (ins.op === 'ENV') {
      for (const [k, v] of ins.pairs) env.set(k, substitute(v ?? '', scope()));
    } else if (ins.op === 'USER') {
      want.User = substitute(ins.text, scope());
    } else if (ins.op === 'WORKDIR') {
      const dir = substitute(ins.text, scope());
      want.WorkingDir = dir.startsWith('/') ? dir : `${want.WorkingDir.replace(/\/$/, '')}/${dir}`;
    } else if (ins.op === 'ENTRYPOINT') {
      want.Entrypoint = execForm(ins.text);
      want.Cmd = null;
    } else if (ins.op === 'CMD') {
      want.Cmd = execForm(ins.text);
    } else if (ins.op === 'EXPOSE') {
      for (const p of words(ins.text)) want.ExposedPorts[p.includes('/') ? p : `${p}/tcp`] = {};
    } else if (ins.op === 'LABEL') {
      for (const [k, v] of ins.pairs) want.Labels[k] = v;
    }
  }
  want.Env = [...env].map(([k, v]) => `${k}=${v}`);
  return want;
}
