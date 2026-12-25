/**
 * PackagePublisher — browser-direct S3 upload client.
 *
 * Flow:
 *   1. POST /api/request-upload  — access key check + signed URL generation
 *   2. Upload each file as the generator yields it:
 *        • < 100 MB: single PUT to pre-signed URL
 *        • ≥ 100 MB: multipart — batch-fetch part URLs, upload parts, complete
 *   3. POST /api/finalize-upload — server verifies + builds share link
 *
 * Data never passes through the share server; it goes browser → S3 directly.
 */

import type { PackageFile, PackageFileInfo } from './PackageExporter.js';

// ──────────────────────────────────────────────────────────────────────────────
// Public types
// ──────────────────────────────────────────────────────────────────────────────

export interface PublishConfig {
    shareServerUrl: string;
    /** Plaintext key sent over HTTPS — the server hashes and compares. */
    accessKey: string;
}

export type UploadProgressCallback = (
    fileIndex: number,
    totalFiles: number,
    bytesUploaded: number,
    bytesTotal: number,
    fileName: string,
) => void;

export class PublishError extends Error {
    constructor(
        message: string,
        public readonly httpStatus?: number,
        public readonly retryable = false,
    ) {
        super(message);
        this.name = 'PublishError';
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Constants
// ──────────────────────────────────────────────────────────────────────────────

const SMALL_FILE_THRESHOLD = 100 * 1024 * 1024;  // 100 MB
const MIN_PART_SIZE = 8 * 1024 * 1024;            // 8 MB
const MAX_PARTS = 10_000;
const PART_URL_BATCH_SIZE = 100;
const MAX_PART_RETRIES = 3;
const MULTIPART_CONCURRENCY = 4;

// ──────────────────────────────────────────────────────────────────────────────
// Server response types (internal)
// ──────────────────────────────────────────────────────────────────────────────

interface UploadFileDescriptor {
    name: string;
    putUrl?: string;              // small file — single PUT
    multipartUploadId?: string;   // large file — multipart
}

interface RequestUploadResponse {
    uploadId: string;
    uploads: UploadFileDescriptor[];
}

interface PartUrlInfo {
    partNumber: number;
    putUrl: string;
}

interface GetPartUrlsResponse {
    partSize: number;
    parts: PartUrlInfo[];
}

// ──────────────────────────────────────────────────────────────────────────────
// PartAccumulator — buffers stream chunks into fixed-size upload parts
// ──────────────────────────────────────────────────────────────────────────────

class PartAccumulator {
    private chunks: Uint8Array[] = [];
    private buffered = 0;

    constructor(private readonly partSize: number) {}

    /** Append a chunk to the internal buffer. */
    push(chunk: Uint8Array): void {
        this.chunks.push(chunk);
        this.buffered += chunk.byteLength;
    }

    /**
     * If the buffer contains >= partSize bytes, drain and return exactly one part.
     * Returns null when no full part is ready.
     * Call in a while loop after push() to drain all full parts from a large chunk.
     */
    tryDrain(): Uint8Array | null {
        return this.buffered >= this.partSize ? this.drain(this.partSize) : null;
    }

    /** Drain all remaining buffered data as a final (possibly partial) part. */
    flush(): Uint8Array | null {
        return this.buffered > 0 ? this.drain(this.buffered) : null;
    }

    private drain(bytes: number): Uint8Array {
        const out = new Uint8Array(bytes);
        let pos = 0;
        let remaining = bytes;
        while (remaining > 0 && this.chunks.length > 0) {
            const chunk = this.chunks[0];
            const take = Math.min(chunk.byteLength, remaining);
            out.set(chunk.subarray(0, take), pos);
            pos += take;
            remaining -= take;
            this.buffered -= take;
            if (take === chunk.byteLength) {
                this.chunks.shift();
            } else {
                this.chunks[0] = chunk.subarray(take);
            }
        }
        return out;
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// XHR helpers
// ──────────────────────────────────────────────────────────────────────────────

function xhrPut(
    url: string,
    data: Uint8Array,
    onProgress?: (loaded: number, total: number) => void,
    abortSignal?: AbortSignal,
): Promise<{ etag: string | null }> {
    return new Promise((resolve, reject) => {
        if (abortSignal?.aborted) {
            reject(new DOMException('Aborted', 'AbortError'));
            return;
        }

        const xhr = new XMLHttpRequest();
        const onAbort = (): void => {
            xhr.abort();
            reject(new DOMException('Aborted', 'AbortError'));
        };
        abortSignal?.addEventListener('abort', onAbort, { once: true });

        xhr.open('PUT', url);
        if (onProgress) {
            xhr.upload.onprogress = (e): void => {
                if (e.lengthComputable) onProgress(e.loaded, e.total);
            };
        }
        xhr.onload = (): void => {
            abortSignal?.removeEventListener('abort', onAbort);
            if (xhr.status >= 200 && xhr.status < 300) {
                resolve({ etag: xhr.getResponseHeader('ETag') });
            } else if (xhr.status === 403) {
                reject(new PublishError('Upload URL expired — please retry', 403));
            } else {
                reject(new PublishError(`S3 PUT failed: HTTP ${xhr.status}`, xhr.status, xhr.status >= 500));
            }
        };
        xhr.onerror = (): void => {
            abortSignal?.removeEventListener('abort', onAbort);
            reject(new PublishError('Network error during upload', undefined, true));
        };
        // .slice() returns a new ArrayBuffer (not SharedArrayBuffer), satisfying XHR's type constraint
        xhr.send(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer);
    });
}

async function jsonPost<T>(
    url: string,
    body: unknown,
    abortSignal?: AbortSignal,
): Promise<T> {
    const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: abortSignal,
    });
    if (!res.ok) {
        let detail = '';
        try { detail = await res.text(); } catch { /* ignore */ }
        const retryable = res.status >= 500;
        if (res.status === 401 || res.status === 403) {
            throw new PublishError('Invalid or expired access key', res.status);
        }
        if (res.status === 429) {
            throw new PublishError('Upload quota exceeded', 429);
        }
        throw new PublishError(
            `Server error ${res.status}${detail ? `: ${detail}` : ''}`,
            res.status,
            retryable,
        );
    }
    return res.json() as Promise<T>;
}

// ──────────────────────────────────────────────────────────────────────────────
// PackagePublisher
// ──────────────────────────────────────────────────────────────────────────────

export class PackagePublisher {
    constructor(private readonly config: PublishConfig) {}

    /**
     * Publish a package to S3 via the share server.
     *
     * @param fileList  Pre-computed file list (names + estimated sizes) so the
     *                  server can set up uploads before packing starts.
     * @param fileStream Generator that yields PackageFile objects one at a time.
     * @param onProgress Optional progress callback.
     * @param abortSignal Optional abort signal for cancellation.
     */
    async publish(
        fileList: PackageFileInfo[],
        fileStream: AsyncGenerator<PackageFile>,
        onProgress?: UploadProgressCallback,
        abortSignal?: AbortSignal,
    ): Promise<{ shareLink: string; expiresAt: string }> {
        const { shareServerUrl, accessKey } = this.config;

        // ── 1. Request upload session ──────────────────────────────────────
        const requestBody = { accessKey, files: fileList };
        let sessionResp: RequestUploadResponse;
        try {
            sessionResp = await jsonPost<RequestUploadResponse>(
                `${shareServerUrl}/api/request-upload`,
                requestBody,
                abortSignal,
            );
        } catch (err) {
            throw this.wrapError(err, 'Failed to start upload session');
        }

        const { uploadId, uploads } = sessionResp;
        const uploadMap = new Map<string, UploadFileDescriptor>(
            uploads.map(u => [u.name, u]),
        );

        // ── 2. Upload each file as the generator yields it ─────────────────
        let fileIndex = 0;
        const totalFiles = fileList.length;

        try {
            for await (const file of fileStream) {
                this.checkAbort(abortSignal);

                const descriptor = uploadMap.get(file.name);
                if (!descriptor) {
                    throw new PublishError(`Server did not provide upload info for "${file.name}"`);
                }

                if (file.stream) {
                    // Streamed file — always uses multipart (large by construction)
                    if (!descriptor.multipartUploadId) {
                        throw new PublishError(`Server must assign multipart upload for streamed file "${file.name}"`);
                    }
                    await this.uploadStreamedMultipartFile(
                        file, fileIndex, totalFiles,
                        uploadId,
                        shareServerUrl, accessKey,
                        onProgress, abortSignal,
                    );
                } else if (file.sizeBytes < SMALL_FILE_THRESHOLD && descriptor.putUrl) {
                    await this.uploadSmallFile(
                        file, fileIndex, totalFiles,
                        descriptor.putUrl,
                        onProgress, abortSignal,
                    );
                } else {
                    if (!descriptor.multipartUploadId) {
                        throw new PublishError(`No multipart upload ID for large file "${file.name}"`);
                    }
                    await this.uploadMultipartFile(
                        file, fileIndex, totalFiles,
                        uploadId,
                        shareServerUrl, accessKey,
                        onProgress, abortSignal,
                    );
                }

                fileIndex++;
            }
        } catch (err) {
            // Attempt to clean up multipart debris on any failure
            if (!(err instanceof DOMException && err.name === 'AbortError')) {
                void this.tryAbortUpload(shareServerUrl, accessKey, uploadId);
            } else {
                void this.tryAbortUpload(shareServerUrl, accessKey, uploadId);
            }
            throw err;
        }

        // ── 3. Finalize ────────────────────────────────────────────────────
        try {
            const result = await jsonPost<{ shareLink: string; expiresAt: string }>(
                `${shareServerUrl}/api/finalize-upload`,
                { accessKey, uploadId },
                abortSignal,
            );
            return result;
        } catch (err) {
            throw this.wrapError(err, 'Failed to finalize upload');
        }
    }

    // ── Small file: single PUT ─────────────────────────────────────────────

    private async uploadSmallFile(
        file: PackageFile,
        fileIndex: number,
        totalFiles: number,
        putUrl: string,
        onProgress?: UploadProgressCallback,
        abortSignal?: AbortSignal,
    ): Promise<void> {
        await xhrPut(
            putUrl,
            file.data!,
            (loaded, total) => onProgress?.(fileIndex, totalFiles, loaded, total, file.name),
            abortSignal,
        );
        onProgress?.(fileIndex, totalFiles, file.sizeBytes, file.sizeBytes, file.name);
    }

    // ── Large file: multipart upload ───────────────────────────────────────

    private async uploadMultipartFile(
        file: PackageFile,
        fileIndex: number,
        totalFiles: number,
        uploadId: string,
        serverUrl: string,
        accessKey: string,
        onProgress?: UploadProgressCallback,
        abortSignal?: AbortSignal,
    ): Promise<void> {
        const partSize = Math.max(MIN_PART_SIZE, Math.ceil(file.sizeBytes / MAX_PARTS));
        const totalParts = Math.ceil(file.sizeBytes / partSize);
        const parts: Array<{ partNumber: number; etag: string }> = [];
        let committedBytes = 0;

        // Fetch and upload in batches of PART_URL_BATCH_SIZE
        let partIndex = 0;
        while (partIndex < totalParts) {
            this.checkAbort(abortSignal);

            const batchStart = partIndex + 1;
            const batchCount = Math.min(PART_URL_BATCH_SIZE, totalParts - partIndex);

            const batchResp = await jsonPost<GetPartUrlsResponse>(
                `${serverUrl}/api/get-part-urls`,
                {
                    accessKey,
                    uploadId,
                    fileName: file.name,
                    startPart: batchStart,
                    count: batchCount,
                },
                abortSignal,
            );

            const inFlightLoaded = new Map<number, number>();
            const emitProgress = (): void => {
                let inFlightBytes = 0;
                for (const v of inFlightLoaded.values()) inFlightBytes += v;
                onProgress?.(fileIndex, totalFiles, committedBytes + inFlightBytes, file.sizeBytes, file.name);
            };

            const uploadPartWithRetry = async (partInfo: PartUrlInfo): Promise<{ partNumber: number; etag: string; bytes: number }> => {
                this.checkAbort(abortSignal);

                const byteStart = (partInfo.partNumber - 1) * partSize;
                const byteEnd = Math.min(byteStart + partSize, file.sizeBytes);
                const chunk = file.data!.subarray(byteStart, byteEnd);

                let lastError: unknown;
                for (let attempt = 0; attempt < MAX_PART_RETRIES; attempt++) {
                    try {
                        inFlightLoaded.set(partInfo.partNumber, 0);
                        const result = await xhrPut(
                            partInfo.putUrl,
                            chunk,
                            (loaded) => {
                                inFlightLoaded.set(partInfo.partNumber, loaded);
                                emitProgress();
                            },
                            abortSignal,
                        );
                        inFlightLoaded.delete(partInfo.partNumber);
                        emitProgress();
                        return {
                            partNumber: partInfo.partNumber,
                            etag: result.etag ?? '',
                            bytes: chunk.byteLength,
                        };
                    } catch (err) {
                        if (err instanceof DOMException && err.name === 'AbortError') throw err;
                        lastError = err;
                        inFlightLoaded.delete(partInfo.partNumber);
                        emitProgress();
                        if (err instanceof PublishError && !err.retryable) throw err;
                        // Wait briefly before retry
                        await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
                    }
                }
                throw lastError instanceof Error ? lastError : new PublishError('Multipart upload failed');
            };

            // Upload parts in parallel to improve throughput on high-latency links.
            let cursor = 0;
            const workerCount = Math.min(MULTIPART_CONCURRENCY, batchResp.parts.length);
            const workers: Array<Promise<void>> = [];
            for (let w = 0; w < workerCount; w++) {
                workers.push((async () => {
                    while (cursor < batchResp.parts.length) {
                        this.checkAbort(abortSignal);
                        const current = cursor++;
                        const uploaded = await uploadPartWithRetry(batchResp.parts[current]);
                        parts.push({ partNumber: uploaded.partNumber, etag: uploaded.etag });
                        committedBytes += uploaded.bytes;
                        emitProgress();
                    }
                })());
            }
            await Promise.all(workers);

            partIndex += batchCount;
        }

        // Complete the multipart upload
        parts.sort((a, b) => a.partNumber - b.partNumber);
        await jsonPost(
            `${serverUrl}/api/complete-multipart`,
            { accessKey, uploadId, fileName: file.name, parts },
            abortSignal,
        );
    }

    // ── Streamed large file: multipart upload with pull-based backpressure ─

    private async uploadStreamedMultipartFile(
        file: PackageFile,
        fileIndex: number,
        totalFiles: number,
        uploadId: string,
        serverUrl: string,
        accessKey: string,
        onProgress?: UploadProgressCallback,
        abortSignal?: AbortSignal,
    ): Promise<void> {
        const partSize = Math.max(MIN_PART_SIZE, Math.ceil(file.sizeBytes / MAX_PARTS));
        const accumulator = new PartAccumulator(partSize);
        const completedParts: Array<{ partNumber: number; etag: string }> = [];
        let nextPartNumber = 1;
        let committedBytes = 0;

        // URL cache: fetch in batches of PART_URL_BATCH_SIZE on demand
        let nextBatchStart = 1;
        const urlCache = new Map<number, string>();

        const ensureUrls = async (partNumber: number): Promise<void> => {
            if (urlCache.has(partNumber)) return;
            const totalParts = Math.ceil(file.sizeBytes / partSize);
            const batchCount = Math.min(PART_URL_BATCH_SIZE, totalParts - nextBatchStart + 1);
            if (batchCount <= 0) throw new PublishError(`No URL batch available for part ${partNumber}`);
            const resp = await jsonPost<GetPartUrlsResponse>(
                `${serverUrl}/api/get-part-urls`,
                { accessKey, uploadId, fileName: file.name, startPart: nextBatchStart, count: batchCount },
                abortSignal,
            );
            for (const p of resp.parts) urlCache.set(p.partNumber, p.putUrl);
            nextBatchStart += batchCount;
        };

        // Bounded concurrency: promises in inFlight never reject (errors stored in firstError)
        const inFlight = new Set<Promise<void>>();
        const inFlightLoaded = new Map<number, number>();
        let firstError: unknown = null;

        const emitProgress = (): void => {
            let inFlightBytes = 0;
            for (const v of inFlightLoaded.values()) inFlightBytes += v;
            onProgress?.(fileIndex, totalFiles, committedBytes + inFlightBytes, file.sizeBytes, file.name);
        };

        const awaitSlot = async (): Promise<void> => {
            if (firstError) throw firstError;
            while (inFlight.size >= MULTIPART_CONCURRENCY) {
                await Promise.race(inFlight); // never rejects — errors stored in firstError
                if (firstError) throw firstError;
            }
        };

        const launchPart = (data: Uint8Array, partNumber: number, putUrl: string): void => {
            const p: Promise<void> = (async () => {
                let lastError: unknown;
                for (let attempt = 0; attempt < MAX_PART_RETRIES; attempt++) {
                    try {
                        inFlightLoaded.set(partNumber, 0);
                        const result = await xhrPut(putUrl, data, (loaded) => {
                            inFlightLoaded.set(partNumber, loaded);
                            emitProgress();
                        }, abortSignal);
                        inFlightLoaded.delete(partNumber);
                        committedBytes += data.byteLength;
                        emitProgress();
                        completedParts.push({ partNumber, etag: result.etag ?? '' });
                        return;
                    } catch (err) {
                        if (err instanceof DOMException && err.name === 'AbortError') throw err;
                        lastError = err;
                        inFlightLoaded.delete(partNumber);
                        emitProgress();
                        if (err instanceof PublishError && !err.retryable) throw err;
                        await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
                    }
                }
                throw lastError instanceof Error ? lastError : new PublishError('Multipart upload failed');
            })().then(
                () => { inFlight.delete(p); },
                (err: unknown) => {
                    inFlight.delete(p);
                    if (!firstError) firstError = err;
                },
            );
            inFlight.add(p);
        };

        for await (const chunk of file.stream!) {
            this.checkAbort(abortSignal);
            accumulator.push(chunk);
            // Drain all full parts from the accumulator — a single chunk may be
            // larger than partSize (the packer emits chunks of up to 16 MB), so we loop until empty.
            let part: Uint8Array | null;
            while ((part = accumulator.tryDrain()) !== null) {
                await ensureUrls(nextPartNumber);
                const putUrl = urlCache.get(nextPartNumber)!;
                urlCache.delete(nextPartNumber);
                await awaitSlot();
                this.checkAbort(abortSignal);
                launchPart(part, nextPartNumber++, putUrl);
            }
        }

        const last = accumulator.flush();
        if (last !== null) {
            await ensureUrls(nextPartNumber);
            const putUrl = urlCache.get(nextPartNumber)!;
            urlCache.delete(nextPartNumber);
            await awaitSlot();
            this.checkAbort(abortSignal);
            launchPart(last, nextPartNumber++, putUrl);
        }

        // Drain all in-flight uploads; propagate any deferred error
        await Promise.all([...inFlight]);
        if (firstError) throw firstError;

        completedParts.sort((a, b) => a.partNumber - b.partNumber);
        await jsonPost(
            `${serverUrl}/api/complete-multipart`,
            { accessKey, uploadId, fileName: file.name, parts: completedParts },
            abortSignal,
        );
    }

    // ── Abort cleanup ──────────────────────────────────────────────────────

    private async tryAbortUpload(serverUrl: string, accessKey: string, uploadId: string): Promise<void> {
        try {
            await fetch(`${serverUrl}/api/abort-upload`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ accessKey, uploadId }),
            });
        } catch {
            // Best-effort — log but don't throw
            console.warn('[PackagePublisher] Failed to call abort-upload endpoint');
        }
    }

    private checkAbort(signal?: AbortSignal): void {
        if (signal?.aborted) {
            throw new DOMException('Aborted', 'AbortError');
        }
    }

    private wrapError(err: unknown, context: string): Error {
        if (err instanceof PublishError || err instanceof DOMException) return err as Error;
        const msg = err instanceof Error ? err.message : String(err);
        return new PublishError(`${context}: ${msg}`);
    }
}
