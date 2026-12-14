import {
  ColorReductionProgress,
  ColorReductionResult,
  reduceMeshAlbedoColorsFromBuffers,
} from '../core/aiAssistColorReduce';

export interface ReduceWorkerRequest {
  jobId: number;
  positions: Float32Array;
  filledColors: Float32Array;
  triStatus: Uint8Array;
  triangleManual?: Uint8Array;
  sampleCounts?: Uint32Array;
  rawAssigned?: Uint8Array;
  faceParts?: Uint32Array;
  threshold?: number;
}

export type ReduceWorkerResponse =
  | {
      type: 'progress';
      jobId: number;
      progress: ColorReductionProgress;
    }
  | {
      type: 'done';
      jobId: number;
      result: ColorReductionResult;
    }
  | {
      type: 'error';
      jobId: number;
      message: string;
    };

const PROGRESS_INTERVAL_MS = 150;

self.onmessage = (event: MessageEvent<ReduceWorkerRequest>) => {
  const {
    jobId,
    positions,
    filledColors,
    triStatus,
    triangleManual,
    sampleCounts,
    rawAssigned,
    faceParts,
    threshold,
  } = event.data;
  try {
    let lastSent = 0;
    const result = reduceMeshAlbedoColorsFromBuffers(
      positions,
      filledColors,
      triStatus,
      (progress) => {
        const now = performance.now();
        if (lastSent === 0 || progress.percent >= 90 || now - lastSent >= PROGRESS_INTERVAL_MS) {
          lastSent = now;
          const msg: ReduceWorkerResponse = { type: 'progress', jobId, progress };
          self.postMessage(msg);
        }
      },
      triangleManual ?? null,
      sampleCounts ?? null,
      rawAssigned ?? null,
      faceParts ?? null,
      threshold
    );
    const doneMsg: ReduceWorkerResponse = { type: 'done', jobId, result };
    const transferList: Transferable[] = [result.triCluster.buffer];
    if (result.diagnostics?.triStep1ClusterId) {
      transferList.push(result.diagnostics.triStep1ClusterId.buffer);
    }
    (self as unknown as Worker).postMessage(doneMsg, transferList);
  } catch (err) {
    const errMsg: ReduceWorkerResponse = {
      type: 'error',
      jobId,
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(errMsg);
  }
};
