// An in-memory repository at one commit, shaped like the real source (git or GitHub).
export function fakeSource(files, { commit = 'c0ffee'.padEnd(40, '0') } = {}) {
  return {
    commit,
    async resolve(ref) {
      if (!commit.startsWith(ref)) throw new Error(`unknown commit ${ref}`);
      return commit;
    },
    async file(at, path) {
      if (at !== commit) throw new Error(`unknown commit ${at}`);
      return files[path] === undefined ? undefined : Buffer.from(files[path]);
    },
    async list(at, dir) {
      if (at !== commit) throw new Error(`unknown commit ${at}`);
      const prefix = dir.replace(/\/$/, '') + '/';
      return Object.keys(files).filter((p) => p.startsWith(prefix));
    },
  };
}
