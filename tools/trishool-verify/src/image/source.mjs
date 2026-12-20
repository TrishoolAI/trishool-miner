// The repository files an image is compared against, at one commit: a local git clone
// (`git show`, no network) or GitHub (the public repo over HTTPS). Both resolve a short commit
// to the full one, so a report always names exactly what it compared against.

import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = promisify(execFile);
const MAX = 64 * 1024 * 1024;

export function gitSource(dir) {
  const git = (args, encoding = 'buffer') => run('git', ['-C', dir, ...args], { encoding, maxBuffer: MAX });
  return {
    describe: `git clone ${dir}`,
    async resolve(ref) {
      const { stdout } = await git(['rev-parse', '--verify', `${ref}^{commit}`], 'utf8').catch(() => {
        throw new Error(`commit ${ref} is not in ${dir} (git fetch first?)`);
      });
      return stdout.trim();
    },
    async file(commit, path) {
      try {
        const { stdout } = await git(['cat-file', 'blob', `${commit}:${path}`]);
        return stdout;
      } catch {
        return undefined;
      }
    },
    async list(commit, path) {
      const { stdout } = await git(['ls-tree', '-r', '--name-only', commit, '--', path], 'utf8');
      return stdout.split('\n').filter(Boolean);
    },
  };
}

export function githubSource(repo = 'TrishoolAI/trishool-miner', { fetch = globalThis.fetch } = {}) {
  const get = (url) => fetch(url, { headers: { 'User-Agent': 'trishool-verify' }, signal: AbortSignal.timeout(60_000) });
  const trees = new Map();
  return {
    describe: `https://github.com/${repo}`,
    async resolve(ref) {
      const answer = await get(`https://api.github.com/repos/${repo}/commits/${ref}`);
      if (!answer.ok) throw new Error(`GitHub ${repo}: commit ${ref} answered HTTP ${answer.status}`);
      return (await answer.json()).sha;
    },
    async file(commit, path) {
      const answer = await get(`https://raw.githubusercontent.com/${repo}/${commit}/${path}`);
      if (answer.status === 404) return undefined;
      if (!answer.ok) throw new Error(`GitHub ${repo}/${path}: HTTP ${answer.status}`);
      return Buffer.from(await answer.arrayBuffer());
    },
    async list(commit, path) {
      if (!trees.has(commit)) {
        const answer = await get(`https://api.github.com/repos/${repo}/git/trees/${commit}?recursive=1`);
        if (!answer.ok) throw new Error(`GitHub ${repo}: tree ${commit} answered HTTP ${answer.status}`);
        trees.set(commit, (await answer.json()).tree.filter((t) => t.type === 'blob').map((t) => t.path));
      }
      const prefix = `${path.replace(/\/$/, '')}/`;
      return trees.get(commit).filter((p) => p.startsWith(prefix));
    },
  };
}
