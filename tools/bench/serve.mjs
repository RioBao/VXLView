/**
 * Minimal static server for the benchmarks: serves a build directory, and a
 * data directory with HTTP Range support (206), the way S3 serves .vxl files.
 * HTTP/1.1, so the browser's six-connections-per-host limit applies as it does
 * for a bucket without a CDN.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const TYPES = {
    '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
    '.png': 'image/png', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.woff2': 'font/woff2',
};

/** Resolve `urlPath` inside `root`, or null if it escapes it or isn't a file. */
function resolveFile(root, urlPath) {
    const file = path.join(root, decodeURIComponent(urlPath));
    if (!file.startsWith(root)) return null;
    try {
        return fs.statSync(file).isFile() ? file : null;
    } catch {
        return null;
    }
}

/**
 * @param {{ dist: string, data?: string, port?: number }} options
 * @returns {Promise<{ origin: string, close: () => void }>}
 */
export function serve({ dist, data, port = 0 }) {
    // Normalised, so the inside-the-root check below compares like with like.
    dist = path.resolve(dist);
    if (data) data = path.resolve(data);
    const server = http.createServer((req, res) => {
        const urlPath = new URL(req.url, 'http://localhost').pathname;
        const file = resolveFile(dist, urlPath === '/' ? '/index.html' : urlPath)
            ?? (data ? resolveFile(data, urlPath) : null);
        if (!file) {
            res.writeHead(404).end('Not found');
            return;
        }
        const size = fs.statSync(file).size;
        const headers = {
            'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream',
            'Accept-Ranges': 'bytes',
            'Cache-Control': 'no-store',
        };
        const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
        if (!range) {
            res.writeHead(200, { ...headers, 'Content-Length': size });
            fs.createReadStream(file).pipe(res);
            return;
        }
        const start = Number(range[1]);
        const end = Math.min(size - 1, range[2] === '' ? size - 1 : Number(range[2]));
        if (start > end) {
            res.writeHead(416, { 'Content-Range': `bytes */${size}` }).end();
            return;
        }
        res.writeHead(206, {
            ...headers,
            'Content-Range': `bytes ${start}-${end}/${size}`,
            'Content-Length': end - start + 1,
        });
        fs.createReadStream(file, { start, end }).pipe(res);
    });
    return new Promise((resolve) => {
        server.listen(port, '127.0.0.1', () => {
            resolve({
                origin: `http://127.0.0.1:${server.address().port}`,
                close: () => { server.closeAllConnections?.(); server.close(); },
            });
        });
    });
}
