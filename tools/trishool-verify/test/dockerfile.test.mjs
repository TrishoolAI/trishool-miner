import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseDockerfile, finalStage, expectedConfig } from '../src/image/dockerfile.mjs';

const repoFile = (p) => readFileSync(new URL(`../../../${p}`, import.meta.url), 'utf8');

test('reads the engine Dockerfile: base from the ARG default, flags and bind mounts of each RUN', () => {
  const df = parseDockerfile(repoFile('image/engine.Dockerfile'));
  const stage = finalStage(df, {});

  assert.equal(stage.from, 'vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56');
  const ops = stage.instructions.map((i) => i.op);
  assert.deepEqual(ops, ['ENV', 'RUN', 'RUN', 'COPY', 'RUN', 'ARG', 'RUN', 'ENTRYPOINT']);
  const patch = stage.instructions[2];
  assert.deepEqual(patch.mounts, [{ type: 'bind', source: 'image/patch_hidden_states_cpu.py', target: '/tmp/patch_hidden_states_cpu.py' }]);
  assert.equal(patch.command, 'python3 /tmp/patch_hidden_states_cpu.py');
  const copy = stage.instructions[3];
  assert.equal(copy.dest, '/opt/trishool/');
  assert.equal(copy.sources.length, 8);
});

test('a build arg replaces the ARG default; COPY flags are read', () => {
  const df = parseDockerfile(repoFile('image/training.Dockerfile'));
  const stage = finalStage(df, { ENGINE_IMAGE: 'ghcr.io/x/engine@sha256:' + 'e'.repeat(64) });

  assert.equal(stage.from, 'ghcr.io/x/engine@sha256:' + 'e'.repeat(64));
  const copy = stage.instructions.find((i) => i.op === 'COPY' && i.chmod);
  assert.equal(copy.chmod, '0755');
  assert.deepEqual(copy.sources, ['image/training/entrypoint.sh']);
  assert.equal(copy.dest, '/usr/local/bin/trishool-training');
});

test('the config the Dockerfile asks for: env on top of the base, user, workdir, entrypoint, cmd reset', () => {
  const df = parseDockerfile(repoFile('image/agent.Dockerfile'));
  const stage = finalStage(df, {});
  const base = { Env: ['PATH=/usr/local/bin:/usr/bin', 'LANG=C.UTF-8'], Cmd: ['python3'] };

  const want = expectedConfig(stage, base);

  assert.equal(want.User, '10001:10001');
  assert.equal(want.WorkingDir, '/data');
  assert.deepEqual(want.Entrypoint, ['python', '-m', 'trishool_miner.agent']);
  assert.equal(want.Cmd, null);
  assert.ok(want.Env.includes('PATH=/opt/venv/bin:/usr/local/bin:/usr/bin'));
  assert.ok(want.Env.includes('SOURCE_DATE_EPOCH=0'));
  assert.ok(want.Env.includes('LANG=C.UTF-8'));
});

test('multi-stage: COPY --from names its stage', () => {
  const df = parseDockerfile('ARG B=x\nFROM ${B} AS one\nRUN true\nFROM scratch\nCOPY --from=one /a /b\nCMD ["c"]\n');
  const stage = finalStage(df, {});

  assert.equal(stage.from, 'scratch');
  assert.equal(stage.instructions[0].from, 'one');
  assert.deepEqual(expectedConfig(stage, {}).Cmd, ['c']);
});
