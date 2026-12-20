// The customer's side of Trishool's sealed scheme `mlkem768-hkdf-sha256-chacha20poly1305-gzip`
// (box protocol v1, "Sealed requests"; Python twin: services/platform/.../sealed/client.py).
// Portable: Web Crypto (HKDF, SHA-256, gzip streams) plus @noble for ML-KEM-768 and
// ChaCha20-Poly1305, which Web Crypto lacks. Whole (non-streamed) answers only: one request
// proves the channel.

import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';
import { chacha20poly1305 } from '@noble/ciphers/chacha.js';

export const SCHEME = 'mlkem768-hkdf-sha256-chacha20poly1305-gzip';
export const ALGO = 'mlkem768';
export const CT_BYTES = 1088;
export const NONCE_BYTES = 12;
const TAG_BYTES = 16;
const PUBLIC_KEY_BYTES = 1184;
export const PATH = '/v1/chat/completions';
export const REQUEST_INFO = 'e2e-req-v1';
export const ANSWER_INFO = 'e2e-resp-v1';

const subtle = globalThis.crypto.subtle;
const utf8 = new TextEncoder();

export class SealedError extends Error {
  constructor(message) {
    super(message);
    this.name = 'SealedError';
  }
}

// ---- encodings ------------------------------------------------------------------------------

export function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

export function toB64(bytes) {
  return Buffer.from(bytes).toString('base64');
}

export function fromB64(text) {
  if (typeof text !== 'string' || !/^[A-Za-z0-9+/]*={0,2}$/.test(text) || text.length % 4 !== 0) {
    throw new SealedError('expected padded standard base64');
  }
  return new Uint8Array(Buffer.from(text, 'base64'));
}

export function fromB64url(text) {
  if (typeof text !== 'string' || !/^[A-Za-z0-9_-]*$/.test(text)) {
    throw new SealedError('expected unpadded base64url');
  }
  return new Uint8Array(Buffer.from(text, 'base64url'));
}

export function toB64url(bytes) {
  return Buffer.from(bytes).toString('base64url');
}

export async function sha256Hex(bytes) {
  return toHex(new Uint8Array(await subtle.digest('SHA-256', bytes)));
}

/** "mlkem768:" + the first 32 hex of SHA-256 of the raw public key (box keyset.py `_short_id`). */
export async function keyIdOf(publicKey) {
  return `${ALGO}:${(await sha256Hex(publicKey)).slice(0, 32)}`;
}

/** The card's ML-KEM-768 public key (unpadded base64url) as raw bytes, checked for size. */
export function cardKey(publicKeyText) {
  const raw = fromB64url(publicKeyText);
  if (raw.length !== PUBLIC_KEY_BYTES) {
    throw new SealedError('the keyset key is not an ML-KEM-768 public key');
  }
  return raw;
}

// ---- primitives -----------------------------------------------------------------------------

/** HKDF-SHA256, salt = the KEM ciphertext's first 16 bytes, 32-byte ChaCha20-Poly1305 key. */
export async function deriveKey(shared, ct, info) {
  const ikm = await subtle.importKey('raw', shared, 'HKDF', false, ['deriveBits']);
  const bits = await subtle.deriveBits(
    { name: 'HKDF', hash: 'SHA-256', salt: ct.subarray(0, 16), info: utf8.encode(info) },
    ikm,
    256,
  );
  return new Uint8Array(bits);
}

async function through(bytes, stream) {
  const out = new Response(new Blob([bytes]).stream().pipeThrough(stream));
  return new Uint8Array(await out.arrayBuffer());
}

export const gzip = (bytes) => through(bytes, new CompressionStream('gzip'));
export const gunzip = (bytes) => through(bytes, new DecompressionStream('gzip'));

function concat(...parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

function randomBytes(n) {
  return globalThis.crypto.getRandomValues(new Uint8Array(n));
}

/** JSON with sorted keys and no spaces: the box hashes exactly these bytes as `req_sha256`. */
export function sortedJson(value) {
  if (Array.isArray(value)) return `[${value.map(sortedJson).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    const keys = Object.keys(value).filter((k) => value[k] !== undefined).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${sortedJson(value[k])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

// ---- the customer's side ----------------------------------------------------------------------

/**
 * Seal an OpenAI chat body to the box's ML-KEM-768 key. A fresh response key pair is made for
 * this request; its public half travels only inside the ciphertext, so an answer sealed to it
 * can only come from whoever opened the request.
 */
export async function sealRequest(publicKeyText, body, fixed = {}) {
  const maxTokens = body.max_tokens ?? body.max_completion_tokens;
  if (typeof body.model !== 'string' || !Number.isInteger(maxTokens)) {
    throw new SealedError('a sealed body needs model and max_tokens');
  }
  const boxKey = cardKey(publicKeyText);
  const response = ml_kem768.keygen(fixed.responseSeed);
  const sealedBody = { ...body, e2e_response_pk: toB64(response.publicKey) };
  const plaintext = utf8.encode(sortedJson(sealedBody));
  const { cipherText: ct, sharedSecret } = ml_kem768.encapsulate(boxKey);
  const nonce = fixed.nonce ?? randomBytes(NONCE_BYTES);
  const key = await deriveKey(sharedSecret, ct, REQUEST_INFO);
  const sealed = chacha20poly1305(key, nonce).encrypt(await gzip(plaintext));
  const blob = concat(ct, nonce, sealed);
  return {
    blob,
    headers: {
      model: body.model,
      max_tokens: maxTokens,
      body_bytes: plaintext.length,
      stream: body.stream === true,
      path: PATH,
    },
    plaintext,
    responsePublicKey: response.publicKey,
    responseSecretKey: response.secretKey,
  };
}

/** Open the one sealed event of a whole answer: ct || nonce || ciphertext || tag, gzipped JSON. */
export async function openAnswer(sealed, event) {
  const raw = fromB64(event?.e2e);
  if (raw.length < CT_BYTES + NONCE_BYTES + TAG_BYTES) throw new SealedError('the answer is too short');
  const ct = raw.subarray(0, CT_BYTES);
  const nonce = raw.subarray(CT_BYTES, CT_BYTES + NONCE_BYTES);
  const shared = ml_kem768.decapsulate(ct, sealed.responseSecretKey);
  const key = await deriveKey(shared, ct, ANSWER_INFO);
  let opened;
  try {
    opened = chacha20poly1305(key, nonce).decrypt(raw.subarray(CT_BYTES + NONCE_BYTES));
  } catch {
    throw new SealedError('the answer does not open under our response key');
  }
  try {
    const answer = JSON.parse(new TextDecoder().decode(await gunzip(opened)));
    if (answer === null || typeof answer !== 'object' || Array.isArray(answer)) throw new Error();
    return answer;
  } catch {
    throw new SealedError('the answer is not gzipped JSON');
  }
}

/**
 * The receipt's resp_sha256 from an answer as the customer has it (check_v2.answer_sha256):
 * message.content, "\n", then the canonical JSON of choice 0's tool calls ([] if none).
 */
export async function answerSha256(answer) {
  const message = answer?.choices?.[0]?.message ?? {};
  const text = typeof message.content === 'string' ? message.content : '';
  const calls = (message.tool_calls ?? []).map((call, index) => ({
    index: call.index ?? index,
    id: call.id ?? '',
    type: call.type ?? 'function',
    function: { name: call.function?.name ?? '', arguments: call.function?.arguments ?? '' },
  }));
  return sha256Hex(concat(utf8.encode(text), utf8.encode('\n'), utf8.encode(sortedJson(calls))));
}
