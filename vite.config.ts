import { defineConfig } from 'vite';
import type { Plugin } from 'vite';
import * as fs from 'node:fs';
import * as path from 'node:path';

function normalizeBasePath(rawBase: string | undefined): string {
    const trimmed = (rawBase ?? '/').trim();
    if (trimmed === '' || trimmed === '/') return '/';
    let normalized = trimmed;
    if (!normalized.startsWith('/')) normalized = `/${normalized}`;
    if (!normalized.endsWith('/')) normalized = `${normalized}/`;
    return normalized;
}

// Shown in the About box, as %VITE_APP_VERSION% in index.html.
process.env.VITE_APP_VERSION = JSON.parse(fs.readFileSync(path.resolve(__dirname, 'package.json'), 'utf8')).version;

const appBase = normalizeBasePath(process.env.VITE_APP_BASE);

/**
 * Local test datasets live in testdata/ (gitignored), not public/: Vite copies
 * public/ into every build, which would ship gigabytes of scans with a deploy.
 */
const TEST_DATA_DIR = path.resolve(__dirname, 'testdata');

const CONTENT_TYPES: Record<string, string> = {
    '.json': 'application/json',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.zip': 'application/zip',
};

/**
 * Dev only: serve files from testdata/ (and .vxl and .gz from public/) at the app
 * base, with HTTP Range (206) support so VXL streaming works as it does from S3.
 */
function testDataPlugin(): Plugin {
    return {
        name: 'test-data',
        apply: 'serve',
        configureServer(server) {
            server.middlewares.use((req, res, next) => {
                let urlPath = (req.url ?? '').split('?')[0];

                const basePath = server.config.base ?? '/';
                if (basePath !== '/' && urlPath.startsWith(basePath)) {
                    urlPath = `/${urlPath.slice(basePath.length)}`;
                }

                const relativeUrlPath = path.posix.normalize(urlPath.replace(/^\/+/, ''));
                if (
                    relativeUrlPath.startsWith('..') ||
                    relativeUrlPath.includes('\0') ||
                    relativeUrlPath === ''
                ) {
                    res.statusCode = 403;
                    res.end();
                    return;
                }

                // testdata/ serves any file type. From public/, .vxl needs the Range handling, and Vite
                // would send .gz with "Content-Encoding: gzip", which makes the browser's fetch fail.
                const roots = [TEST_DATA_DIR];
                if (/\.(vxl|gz)$/i.test(relativeUrlPath)) roots.push(path.resolve(__dirname, 'public'));

                let filePath: string | null = null;
                for (const root of roots) {
                    const candidate = path.resolve(root, relativeUrlPath);
                    const relativeFsPath = path.relative(root, candidate);
                    if (relativeFsPath.startsWith('..') || path.isAbsolute(relativeFsPath)) {
                        res.statusCode = 403;
                        res.end();
                        return;
                    }
                    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
                        filePath = candidate;
                        break;
                    }
                }
                if (!filePath) return next();

                const fileSize = fs.statSync(filePath).size;
                const rawRangeHeader = req.headers['range'];
                const rangeHeader = Array.isArray(rawRangeHeader) ? rawRangeHeader[0] : rawRangeHeader;

                res.setHeader('Accept-Ranges', 'bytes');
                res.setHeader(
                    'Content-Type',
                    CONTENT_TYPES[path.extname(filePath).toLowerCase()] ?? 'application/octet-stream',
                );

                if (!rangeHeader) {
                    res.setHeader('Content-Length', String(fileSize));
                    res.statusCode = 200;
                    fs.createReadStream(filePath).pipe(res);
                    return;
                }

                const sendRangeNotSatisfiable = (): void => {
                    res.statusCode = 416;
                    res.setHeader('Content-Range', `bytes */${fileSize}`);
                    res.end();
                };

                const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
                if (!match) { sendRangeNotSatisfiable(); return; }

                const hasStart = match[1] !== '';
                const hasEnd = match[2] !== '';
                if (!hasStart && !hasEnd) { sendRangeNotSatisfiable(); return; }

                let start: number;
                let end: number;

                if (hasStart) {
                    start = parseInt(match[1], 10);
                    if (!Number.isFinite(start) || start < 0) { sendRangeNotSatisfiable(); return; }
                    end = hasEnd ? parseInt(match[2], 10) : fileSize - 1;
                    if (!Number.isFinite(end)) { sendRangeNotSatisfiable(); return; }
                    if (end >= fileSize) end = fileSize - 1;
                } else {
                    const suffixLength = parseInt(match[2], 10);
                    if (!Number.isFinite(suffixLength) || suffixLength <= 0) {
                        sendRangeNotSatisfiable();
                        return;
                    }
                    end = fileSize - 1;
                    start = Math.max(fileSize - suffixLength, 0);
                }
                if (start >= fileSize || end < start) { sendRangeNotSatisfiable(); return; }

                res.setHeader('Content-Range', `bytes ${start}-${end}/${fileSize}`);
                res.setHeader('Content-Length', String(end - start + 1));
                res.statusCode = 206;
                fs.createReadStream(filePath, { start, end }).pipe(res);
            });
        },
    };
}

const MAX_PUBLIC_FILE_BYTES = 5 * 1024 * 1024;
/** The one larger file that is meant to ship. */
const SAMPLE_SCAN = path.resolve(__dirname, 'public/samples/desert-iguana.nii.gz');

/** Build only: refuse to copy large files (datasets, packages) from public/ into dist/. */
function publicSizeGuardPlugin(): Plugin {
    return {
        name: 'public-size-guard',
        apply: 'build',
        buildStart() {
            const publicRoot = path.resolve(__dirname, 'public');
            if (!fs.existsSync(publicRoot)) return;
            const oversized: string[] = [];
            const walk = (dir: string): void => {
                for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                    const full = path.join(dir, entry.name);
                    if (entry.isDirectory()) walk(full);
                    else if (full !== SAMPLE_SCAN && fs.statSync(full).size > MAX_PUBLIC_FILE_BYTES) {
                        oversized.push(path.relative(__dirname, full));
                    }
                }
            };
            walk(publicRoot);
            if (oversized.length > 0) {
                this.error(
                    `public/ contains files over ${MAX_PUBLIC_FILE_BYTES / 1024 / 1024} MB, which would be `
                    + `copied into the build: ${oversized.join(', ')}. Move test data to testdata/.`,
                );
            }
        },
    };
}

export default defineConfig({
  base: appBase,
  assetsInclude: ['**/*.wgsl'],
  build: {
    target: 'esnext',
  },
  plugins: [testDataPlugin(), publicSizeGuardPlugin()],
});
