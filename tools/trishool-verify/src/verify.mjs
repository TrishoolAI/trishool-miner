// trishool-verify's combined run against a gateway: one report for our own nonce, checked by
// @phala/aci-verifier (id-1..id-5); our ML-KEM channel (id-6.mlkem); fresh GPU evidence when asked
// (gpu.fresh); and every image the measured compose pins, against this repository. One verdict:
// VERIFIED only if every check that ran passed. id-5 (key custody) is Phala's own "not checked"
// and is shown, not counted. Nothing here stores prompt or answer text.

import { randomBytes } from 'node:crypto';
import { reportTranscript } from '@phala/aci-verifier';
import { checkChannel as mlkemCheck } from './mlkem/check.mjs';
import { checkFreshGpu as freshGpuCheck } from './gpu.mjs';
import { checkImage as imageCheck } from './image/check.mjs';

const TIMEOUT_MS = 120_000;
const PHALA_REQUIRED = ['id-1', 'id-2', 'id-3', 'id-4'];

/** Every image a compose's docker_compose_file names, in order, each once. */
export function imagesOfCompose(appCompose) {
  const file = JSON.parse(appCompose).docker_compose_file ?? '';
  const seen = [];
  for (const m of file.matchAll(/^\s*["']?image["']?:\s*["']?([^"'\s#]+)/gm)) if (!seen.includes(m[1])) seen.push(m[1]);
  return seen;
}

const nameOf = (ref) => ref.split('@')[0].split('/').pop();

export async function verifyBox(options) {
  const {
    gateway, model, apiKey, gpu, images = true, commit,
    fetch = globalThis.fetch,
    transcriptOf = reportTranscript,
    checkChannel = mlkemCheck,
    checkFreshGpu = freshGpuCheck,
    checkImage = imageCheck,
    imageOptions = {},
    log = () => {},
  } = options;
  const base = gateway.replace(/\/+$/, '');
  const notes = [];
  const lines = [];
  const result = { gateway: base, model, lines, notes, images: [] };

  let accepted = options.acceptedComposeHashes ?? [];
  if (accepted.length === 0) {
    const answer = await fetch(`${base}/v1/public/attestations`, { signal: AbortSignal.timeout(TIMEOUT_MS) });
    const list = answer.ok ? await answer.json() : { references: [] };
    accepted = (list.references ?? []).filter((r) => r.approved && typeof r.compose_hash === 'string').map((r) => r.compose_hash.toLowerCase());
    notes.push(`release pinned to the ${accepted.length} approved compose hash(es) on the platform's public list (${base}/v1/public/attestations): pin your own with --accept-compose to not trust that list`);
  }
  result.accepted_compose_hashes = accepted;

  // 1. Our report, for our nonce, checked by Phala's verifier. A saved report must come with the
  //    nonce it was asked for: without it nothing shows the report is fresh.
  const saved = options.savedReport !== undefined;
  if (saved && !/^[0-9a-f]{64}$/.test(options.nonce ?? '')) throw new Error('a saved report needs the nonce it was fetched with (--nonce)');
  const nonce = options.nonce ?? randomBytes(32).toString('hex');
  result.nonce = nonce;
  result.saved_report = saved;
  let report = options.savedReport;
  if (!saved) {
    log('report: fetching for our nonce');
    const url = `${base}/v1/aci/attestation?model=${encodeURIComponent(model)}&nonce=${nonce}${gpu === 'fresh' ? '&gpu=fresh' : ''}`;
    const answer = await fetch(url, { headers: { Authorization: `Bearer ${apiKey}` }, signal: AbortSignal.timeout(TIMEOUT_MS) });
    result.report_http = answer.status;
    if (!answer.ok) {
      lines.push({ id: 'report', title: 'attestation report for our nonce', status: 'fail', detail: `HTTP ${answer.status} ${(await answer.text()).slice(0, 200)}` });
      return finish();
    }
    report = await answer.json();
  } else {
    notes.push('saved report: checked as it was fetched; how fresh it is depends on when its nonce was asked for');
  }
  result.server_id = report.trishool?.server_id ?? null;
  log('report: @phala/aci-verifier');
  const transcript = await transcriptOf(report, nonce, { online: true, acceptedComposeHashes: accepted });
  result.compose_hash = transcript.composeHash ?? null;
  for (const l of transcript.lines) {
    if (l.id === 'id-6') {
      lines.push({ ...l, status: 'n/a', detail: '@phala/aci-verifier knows TLS and X25519 E2EE only; our channel is ML-KEM: see id-6.mlkem' });
    } else {
      lines.push({ ...l, by: '@phala/aci-verifier' });
    }
  }
  const phalaOk = PHALA_REQUIRED.every((id) => transcript.lines.some((l) => l.id === id && l.status === 'pass'));

  // 2. Our ML-KEM channel: one sealed chat to the attested key (its own fresh report).
  if (saved) {
    lines.push({ id: 'id-6.mlkem', title: 'the channel actually used is bound to the attested keyset', status: 'skip', detail: 'not run: it sends one sealed request, so it needs a box serving now', by: 'trishool-verify' });
  } else {
    log('channel: ML-KEM sealed request');
    const channel = await checkChannel({ base, model, apiKey, acceptedComposeHashes: accepted, fetch });
    lines.push({ ...channel.line, by: 'trishool-verify' });
    result.channel_evidence = channel.evidence;
  }

  // 3. Fresh GPU evidence, only on a report Phala verified (its RTMR3 replay backs the boot record).
  if (gpu === 'fresh') {
    if (!phalaOk) {
      lines.push({ id: 'gpu.fresh', title: 'fresh GPU evidence over our nonce', status: 'fail', detail: 'not checked: id-1..id-4 did not all pass', by: 'trishool-verify' });
    } else {
      log('gpu: NVIDIA NRAS');
      const line = await checkFreshGpu({ report, nonce, keysetDigest: transcript.verification.workloadKeysetDigest });
      lines.push({ ...line, by: 'trishool-verify' });
      result.gpu_evidence = line.evidence;
    }
  }

  // 4. The images the measured compose pins (id-4 proves the compose), plus the engine the keyset names.
  if (images) {
    const compose = report.attestation?.evidence?.app_compose;
    if (!phalaOk || !compose) {
      lines.push({ id: 'images', title: 'images against the repo', status: 'fail', detail: !phalaOk ? 'not checked: id-1..id-4 did not all pass' : 'the report has no app_compose', by: 'trishool-verify' });
    } else {
      const refs = imagesOfCompose(compose);
      const engineRef = refs.find((r) => nameOf(r) === 'trishool-engine');
      const running = report.attestation.workload_keyset?.subject?.engine?.digest;
      if (engineRef && running && !engineRef.endsWith(`@${running}`)) {
        refs.push(`${engineRef.split('@')[0]}@${running}`);
        notes.push(`the keyset names engine ${running}, not the compose's: both are checked`);
      }
      const hints = report.attestation.source_provenance?.image_provenance?.images ?? [];
      for (const ref of refs) {
        const digest = ref.split('@')[1];
        const hint = hints.find((h) => h.digest === digest) ?? {};
        const buildArgs = { ...(hint.build_args ?? {}) };
        if (nameOf(ref) === 'trishool-training' && engineRef && buildArgs.ENGINE_IMAGE === undefined) buildArgs.ENGINE_IMAGE = engineRef;
        const given = commit ?? hint.repo_commit ?? undefined;
        log(`image: ${ref}`);
        const checked = await checkImage({
          ref, buildArgs, dockerfile: hint.dockerfile ?? undefined, commit: given,
          commitSource: commit ? 'given (--commit)' : hint.repo_commit ? 'the platform build record' : undefined,
          ...imageOptions, log,
        });
        result.images.push(checked);
        lines.push({
          id: `image:${nameOf(ref)}`, title: `${nameOf(ref)} ${digest.slice(0, 19)}… is its Dockerfile at the commit`, status: checked.status,
          detail: imageDetail(checked), by: 'trishool-verify',
        });
      }
    }
  }
  return finish();

  function finish() {
    const counted = lines.filter((l) => l.status !== 'skip' && l.status !== 'n/a');
    result.verified = counted.length > 0 && counted.every((l) => l.status === 'pass') && phalaRan();
    return result;
  }
  function phalaRan() {
    return PHALA_REQUIRED.every((id) => lines.some((l) => l.id === id));
  }
}

export function imageDetail(checked) {
  const sum = (k) => (checked.layers ?? []).reduce((n, l) => n + l.counts[k], 0);
  const commitText = checked.commit ? `commit ${checked.commit.slice(0, 12)} (${checked.commit_source ?? 'given'})` : 'no commit';
  if (checked.status !== 'pass') return `${commitText}; ${checked.problems.length} problem(s): ${checked.problems.slice(0, 3).join('; ')}`;
  return `${commitText}; base ${checked.base?.layers ?? 0} layers = ${checked.base?.ref?.split("@")[0] ?? "?"}; ${sum('same')} files byte-equal to the repo, ${sum('explained')} explained, 0 unexplained`;
}
