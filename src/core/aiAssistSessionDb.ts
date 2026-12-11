import type {
  AiAssistCapturedView,
  AiAssistViewName,
} from './aiAssistEngine';

const DB_NAME = 'sbs_ai_assist_sessions_db';
const DB_VERSION = 1;
const STORE_NAME = 'sessions';
export const MAX_SAVED_AI_SESSIONS = 3;

export type IdBufferEncoding = 'deflate' | 'rle';

export interface PersistedAiAssistViewRecord {
  view: AiAssistViewName;
  fileName: string;
  pngBlob: Blob;
  compressedIdBuffer: Uint8Array;
  idEncoding: IdBufferEncoding;
  idLength: number;
  depthBuffer: Float32Array;
  cameraMatrix: Float32Array;
  cameraWorldMatrix: Float32Array;
  projectionMatrix: Float32Array;
  resolution: { width: number; height: number };
}

export interface PersistedAiAssistSession {
  sessionId: string;
  modelId: string;
  modelName: string;
  fileHash: string;
  triangleCount: number;
  timestamp: number;
  views: AiAssistViewName[];
  viewRecords: Partial<Record<AiAssistViewName, PersistedAiAssistViewRecord>>;
}

export interface AiAssistSessionSummary {
  sessionId: string;
  modelId: string;
  modelName: string;
  fileHash: string;
  triangleCount: number;
  timestamp: number;
  views: AiAssistViewName[];
}

export interface SaveSessionResult {
  ok: boolean;
  quotaExceeded?: boolean;
  error?: string;
  sessions: AiAssistSessionSummary[];
}

/**
 * Computes a fast, deterministic content hash for a Float32Array mesh buffer.
 */
export function computeMeshFileHash(positions: Float32Array): string {
  const bytes = new Uint8Array(
    positions.buffer,
    positions.byteOffset,
    positions.byteLength
  );
  // Dual 32-bit FNV-1a lanes -> 16-hex-char deterministic hash without crypto API constraints
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  const step = bytes.length > 262144 ? Math.floor(bytes.length / 131072) : 1;
  for (let i = 0; i < bytes.length; i += step) {
    h1 ^= bytes[i];
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= bytes[bytes.length - 1 - i];
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const lenMix = (h1 ^ bytes.length) >>> 0;
  return (
    lenMix.toString(16).padStart(8, '0') +
    (h2 >>> 0).toString(16).padStart(8, '0')
  );
}

/**
 * Lossless RLE + ULEB128 varint compression for Uint32Array ID buffers.
 * Works identically in browser and Node/Vitest without external dependencies.
 */
export function compressIdBufferRle(idBuffer: Uint32Array): Uint8Array {
  const n = idBuffer.length;
  if (n === 0) return new Uint8Array(0);

  const chunks: number[] = [];
  const pushVarint = (val: number) => {
    let v = val >>> 0;
    while (v >= 0x80) {
      chunks.push((v & 0x7f) | 0x80);
      v >>>= 7;
    }
    chunks.push(v);
  };

  let i = 0;
  while (i < n) {
    const val = idBuffer[i] >>> 0;
    let run = 1;
    while (i + run < n && (idBuffer[i + run] >>> 0) === val) {
      run++;
    }
    pushVarint(run - 1);
    pushVarint(val);
    i += run;
  }

  return new Uint8Array(chunks);
}

export function decompressIdBufferRle(
  compressed: Uint8Array,
  expectedLength: number
): Uint32Array {
  const out = new Uint32Array(expectedLength);
  let pos = 0;
  let outIdx = 0;

  const readVarint = (): number => {
    let result = 0;
    let shift = 0;
    while (pos < compressed.length) {
      const b = compressed[pos++];
      result |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return result >>> 0;
  };

  while (pos < compressed.length && outIdx < expectedLength) {
    const run = readVarint() + 1;
    const val = readVarint();
    const end = Math.min(expectedLength, outIdx + run);
    out.fill(val, outIdx, end);
    outIdx = end;
  }

  return out;
}

async function runByteStreamTransform(
  bytes: Uint8Array,
  transform: ReadableWritablePair<Uint8Array, Uint8Array>
): Promise<Uint8Array> {
  const writer = transform.writable.getWriter();
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const writePromise = writer.write(copy).then(() => writer.close());
  const reader = transform.readable.getReader();
  const parts: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      parts.push(value);
      total += value.byteLength;
    }
  }
  await writePromise;
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    merged.set(p, offset);
    offset += p.byteLength;
  }
  return merged;
}

/**
 * Compresses a Uint32Array ID buffer (deflate over raw bytes when supported, else lossless RLE varint).
 */
export async function compressIdBuffer(
  idBuffer: Uint32Array
): Promise<{ data: Uint8Array; encoding: IdBufferEncoding }> {
  const rawBytes = new Uint8Array(
    idBuffer.buffer,
    idBuffer.byteOffset,
    idBuffer.byteLength
  );
  if (typeof CompressionStream !== 'undefined') {
    try {
      const compressed = await runByteStreamTransform(
        rawBytes,
        new CompressionStream('deflate') as unknown as ReadableWritablePair<
          Uint8Array,
          Uint8Array
        >
      );
      return { data: compressed, encoding: 'deflate' };
    } catch {
      // Fall back to RLE varint if CompressionStream fails in the host browser
    }
  }
  return { data: compressIdBufferRle(idBuffer), encoding: 'rle' };
}

/**
 * Restores a compressed Uint32Array ID buffer.
 */
export async function decompressIdBuffer(
  data: Uint8Array,
  encoding: IdBufferEncoding,
  expectedLength: number
): Promise<Uint32Array> {
  if (encoding === 'deflate') {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('DecompressionStream is not supported in this browser.');
    }
    const raw = await runByteStreamTransform(
      data,
      new DecompressionStream('deflate') as unknown as ReadableWritablePair<
        Uint8Array,
        Uint8Array
      >
    );
    const aligned = new Uint8Array(expectedLength * 4);
    aligned.set(raw.subarray(0, aligned.byteLength));
    return new Uint32Array(aligned.buffer);
  }
  return decompressIdBufferRle(data, expectedLength);
}

function isQuotaError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: string; code?: number; message?: string };
  return (
    e.name === 'QuotaExceededError' ||
    e.code === 22 ||
    e.code === 1014 ||
    Boolean(e.message && /quota/i.test(e.message))
  );
}

function openSessionsDb(): Promise<IDBDatabase> {
  if (typeof indexedDB === 'undefined') {
    return Promise.reject(new Error('IndexedDB is unavailable in this environment.'));
  }
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'sessionId' });
        store.createIndex('timestamp', 'timestamp', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB.'));
  });
}

function toSessionSummary(s: PersistedAiAssistSession): AiAssistSessionSummary {
  return {
    sessionId: s.sessionId,
    modelId: s.modelId,
    modelName: s.modelName,
    fileHash: s.fileHash,
    triangleCount: s.triangleCount,
    timestamp: s.timestamp,
    views: [...s.views],
  };
}

/**
 * Lists saved AI Assist capture sessions sorted newest first.
 */
export async function listAiAssistSessions(): Promise<AiAssistSessionSummary[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openSessionsDb();
  try {
    return await new Promise<AiAssistSessionSummary[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => {
        const all = (req.result as PersistedAiAssistSession[]) ?? [];
        all.sort((a, b) => b.timestamp - a.timestamp);
        resolve(all.map(toSessionSummary));
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to list saved sessions.'));
    });
  } finally {
    db.close();
  }
}

/**
 * Loads and decompresses a stored session's views into active in-memory AiAssistCapturedView objects.
 */
export async function loadAiAssistSession(sessionId: string): Promise<{
  summary: AiAssistSessionSummary;
  views: Partial<Record<AiAssistViewName, AiAssistCapturedView>>;
} | null> {
  if (typeof indexedDB === 'undefined') return null;
  const db = await openSessionsDb();
  let rec: PersistedAiAssistSession | undefined;
  try {
    rec = await new Promise<PersistedAiAssistSession | undefined>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(sessionId);
      req.onsuccess = () => resolve(req.result as PersistedAiAssistSession | undefined);
      req.onerror = () => reject(req.error ?? new Error('Failed to load session.'));
    });
  } finally {
    db.close();
  }

  if (!rec) return null;

  const views: Partial<Record<AiAssistViewName, AiAssistCapturedView>> = {};
  for (const [viewKey, vr] of Object.entries(rec.viewRecords)) {
    if (!vr) continue;
    const viewName = viewKey as AiAssistViewName;
    const idBuffer = await decompressIdBuffer(
      vr.compressedIdBuffer,
      vr.idEncoding,
      vr.idLength
    );
    const previewUrl =
      typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function'
        ? URL.createObjectURL(vr.pngBlob)
        : '';
    views[viewName] = {
      view: viewName,
      fileName: vr.fileName,
      pngBlob: vr.pngBlob,
      previewUrl,
      idBuffer,
      depthBuffer:
        vr.depthBuffer instanceof Float32Array
          ? vr.depthBuffer
          : new Float32Array(vr.depthBuffer),
      cameraMatrix:
        vr.cameraMatrix instanceof Float32Array
          ? vr.cameraMatrix
          : new Float32Array(vr.cameraMatrix),
      cameraWorldMatrix:
        vr.cameraWorldMatrix instanceof Float32Array
          ? vr.cameraWorldMatrix
          : new Float32Array(vr.cameraWorldMatrix),
      projectionMatrix:
        vr.projectionMatrix instanceof Float32Array
          ? vr.projectionMatrix
          : new Float32Array(vr.projectionMatrix),
      resolution: { ...vr.resolution },
    };
  }

  return {
    summary: toSessionSummary(rec),
    views,
  };
}

/**
 * Deletes a saved session from IndexedDB and returns the updated list (newest first).
 */
export async function deleteAiAssistSession(
  sessionId: string
): Promise<AiAssistSessionSummary[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openSessionsDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.delete(sessionId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete session.'));
      tx.onabort = () => reject(tx.error ?? new Error('Failed to delete session.'));
    });
  } finally {
    db.close();
  }
  return listAiAssistSessions();
}

/**
 * Compresses view ID buffers and saves a capture session into IndexedDB,
 * keeping at most MAX_SAVED_AI_SESSIONS (3) newest sessions and handling quota errors cleanly.
 */
export async function saveAiAssistSession(params: {
  modelId: string;
  modelName: string;
  fileHash: string;
  triangleCount: number;
  capturedViews: Partial<Record<AiAssistViewName, AiAssistCapturedView>>;
}): Promise<SaveSessionResult> {
  if (typeof indexedDB === 'undefined') {
    return { ok: true, sessions: [] };
  }

  const timestamp = Date.now();
  const sessionId = `${params.fileHash}-${timestamp}`;
  const viewNames = Object.keys(params.capturedViews) as AiAssistViewName[];
  const viewRecords: Partial<Record<AiAssistViewName, PersistedAiAssistViewRecord>> = {};

  for (const viewName of viewNames) {
    const cap = params.capturedViews[viewName];
    if (!cap) continue;
    const { data, encoding } = await compressIdBuffer(cap.idBuffer);
    viewRecords[viewName] = {
      view: viewName,
      fileName: cap.fileName,
      pngBlob: cap.pngBlob,
      compressedIdBuffer: data,
      idEncoding: encoding,
      idLength: cap.idBuffer.length,
      depthBuffer: cap.depthBuffer,
      cameraMatrix: cap.cameraMatrix,
      cameraWorldMatrix: cap.cameraWorldMatrix,
      projectionMatrix: cap.projectionMatrix,
      resolution: { ...cap.resolution },
    };
  }

  const sessionRecord: PersistedAiAssistSession = {
    sessionId,
    modelId: params.modelId,
    modelName: params.modelName,
    fileHash: params.fileHash,
    triangleCount: params.triangleCount,
    timestamp,
    views: viewNames,
    viewRecords,
  };

  const db = await openSessionsDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.put(sessionRecord);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to write session.'));
      tx.onabort = () => reject(tx.error ?? new Error('Session write aborted.'));
    });

    // Enforce retention cap: keep only the 3 newest sessions, delete older ones
    const allSessions = await new Promise<PersistedAiAssistSession[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result as PersistedAiAssistSession[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error('Failed to prune sessions.'));
    });

    allSessions.sort((a, b) => b.timestamp - a.timestamp);
    const toDelete = allSessions.slice(MAX_SAVED_AI_SESSIONS);
    if (toDelete.length > 0) {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        const store = tx.objectStore(STORE_NAME);
        for (const oldRec of toDelete) {
          store.delete(oldRec.sessionId);
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('Failed to delete older sessions.'));
      });
    }

    return {
      ok: true,
      sessions: allSessions.slice(0, MAX_SAVED_AI_SESSIONS).map(toSessionSummary),
    };
  } catch (err) {
    if (isQuotaError(err)) {
      const current = await listAiAssistSessions().catch(() => []);
      return {
        ok: false,
        quotaExceeded: true,
        error: 'Browser storage quota exceeded. Delete an old saved session and try capturing again.',
        sessions: current,
      };
    }
    const current = await listAiAssistSessions().catch(() => []);
    return {
      ok: false,
      error: (err as Error).message || 'Failed to save capture session.',
      sessions: current,
    };
  } finally {
    db.close();
  }
}
