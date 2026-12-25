/**
 * Load-time benchmark: opens a volume in headless Chrome (real GPU) and reports
 * time to first image, time until every view is at full resolution, and time
 * until the volume is fully loaded.
 *
 *   npm run build
 *   npm run bench -- <file.raw> <metadata.(json|volumeinfo|dat)>      local file
 *   npm run bench -- --vxl=walnut/dataset.vxl --latency=80 --mbit=50   remote VXL (path under testdata/)
 *
 * Options:
 *   --rounds=3          runs per build
 *   --base-dist=<dir>   a second build to compare against, e.g. one built from
 *                       another commit: `git worktree add --detach ../base HEAD~1`,
 *                       build it there, then --base-dist=../base/dist.
 *                       Runs alternate base, new, base, new... Compare per round:
 *                       a laptop drifts by tens of percent as it heats up.
 *   --dist=<dir>        build to test instead of ./dist
 *   --nocache           local: turn the brick cache off for the run
 *   --latency=<ms> --mbit=<n>   remote: emulated round-trip time and bandwidth
 *   --scroll=<n>        remote: after loading, scroll XY by n slices and time until sharp again
 *   --timeout=240       seconds to wait for a load
 *   --swiftshader       software WebGPU (slower and noisier; only if the GPU flags fail)
 *   --verbose           print status-text timeline and page warnings
 *
 * Chrome is taken from CHROME_PATH or the default Windows install location.
 * The harness serves dist/ (and testdata/ with HTTP Range, like S3) itself.
 */
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const args = process.argv.slice(2);
const files = args.filter(a => !a.startsWith('--'));
const opt = Object.fromEntries(args.filter(a => a.startsWith('--')).map((a) => {
    const eq = a.indexOf('=');
    return eq < 0 ? [a.slice(2), true] : [a.slice(2, eq), a.slice(eq + 1)];
}));
const rounds = Number(opt.rounds ?? 3);
const timeoutS = Number(opt.timeout ?? 240);
const remote = typeof opt.vxl === 'string';
if (!remote && files.length < 2) {
    console.error('Usage: load-bench.mjs <raw> <metadata> | --vxl=<path under testdata/>   (see the header of this file)');
    process.exit(1);
}

const chromePath = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const gpuFlags = opt.swiftshader
    ? ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader']
    : ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=d3d11'];

/** Runs in the page before any app code: records the timings the report is built from. */
function instrument(config) {
    if (config.noCache) { try { localStorage.setItem('vxlview.brickCache.enabled', 'false'); } catch { /* storage blocked */ } }
    const m = window.__bench = {
        t0: config.remote ? performance.now() : 0,
        firstImage: 0, xySharp: 0, xzSharp: 0, yzSharp: 0, allSharp: 0, status: [],
        reads: 0, readBytes: 0, fetches: [], longTaskMs: 0, longTaskMax: 0,
        sliceBytes: config.sliceBytes,
    };
    const since = () => performance.now() - m.t0;
    document.addEventListener('change', (e) => {
        if (e.target && e.target.id === 'fileInput' && !m.t0) m.t0 = performance.now();
    }, true);

    // Local file reads.
    const origArrayBuffer = Blob.prototype.arrayBuffer;
    Blob.prototype.arrayBuffer = function () {
        const size = this.size;
        const p = origArrayBuffer.call(this);
        p.then(() => { m.reads++; m.readBytes += size; }, () => {});
        return p;
    };

    // Range requests (remote volumes): start, end, bytes.
    const origFetch = window.fetch;
    window.fetch = function (input, init) {
        const range = init && init.headers && (init.headers.Range || init.headers.range);
        if (!range) return origFetch.apply(this, arguments);
        const entry = { start: Math.round(since()), end: 0, bytes: 0, aborted: false };
        m.fetches.push(entry);
        return origFetch.apply(this, arguments).then((resp) => {
            const origBody = resp.arrayBuffer.bind(resp);
            resp.arrayBuffer = () => origBody().then((buf) => {
                entry.end = Math.round(since());
                entry.bytes = buf.byteLength;
                return buf;
            }, (err) => { entry.aborted = true; throw err; });
            return resp;
        }, (err) => { entry.aborted = true; throw err; });
    };

    // First image: the first slice upload after t0. A local file starts with a full-size
    // slice (at least one byte per voxel); a remote volume with a small low-res one
    // (sliceBytes 0 = anything bigger than the 4 KB mask palette).
    if (window.GPUQueue) {
        const origWrite = GPUQueue.prototype.writeBuffer;
        GPUQueue.prototype.writeBuffer = function (buffer, offset, data, dataOffset, size) {
            const bytes = size ?? data.byteLength;
            if (m.t0 && !m.firstImage && bytes >= (m.sliceBytes || 8192)) m.firstImage = since();
            return origWrite.apply(this, arguments);
        };
    }
    try {
        new PerformanceObserver((list) => {
            for (const e of list.getEntries()) {
                if (!m.t0) continue;
                m.longTaskMs += e.duration;
                if (e.duration > m.longTaskMax) m.longTaskMax = e.duration;
            }
        }).observe({ entryTypes: ['longtask'] });
    } catch { /* longtask not supported */ }

    window.addEventListener('DOMContentLoaded', () => {
        const status = document.getElementById('resolution3DStatus');
        if (status) {
            new MutationObserver(() => {
                if (m.t0) m.status.push([Math.round(since()), status.textContent]);
            }).observe(status, { childList: true, characterData: true, subtree: true });
        }
        const lowRes = (axis) => !!document.getElementById('lowres' + axis)?.classList.contains('visible');
        const tick = () => {
            if (m.t0 && m.firstImage) {
                if (!m.xySharp && !lowRes('XY')) m.xySharp = since();
                if (!m.xzSharp && !lowRes('XZ')) m.xzSharp = since();
                if (!m.yzSharp && !lowRes('YZ')) m.yzSharp = since();
                if (!m.allSharp && !lowRes('XY') && !lowRes('XZ') && !lowRes('YZ')) m.allSharp = since();
            }
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    });
}

function sliceBytesFromMetadata(metaPath) {
    const text = fs.readFileSync(metaPath, 'utf8');
    let nx; let ny;
    if (metaPath.endsWith('.json')) {
        [nx, ny] = JSON.parse(text).dimensions;
    } else if (metaPath.endsWith('.dat')) {
        [nx, ny] = /Resolution: *([0-9]+) +([0-9]+)/i.exec(text).slice(1).map(Number);
    } else {
        nx = Number(/SizeX *= *([0-9]+)/.exec(text)[1]);
        ny = Number(/SizeY *= *([0-9]+)/.exec(text)[1]);
    }
    return nx * ny; // a full slice is at least one byte per voxel, whatever the type
}

async function runOnce(origin) {
    const browser = await puppeteer.launch({
        executablePath: chromePath,
        headless: 'new',
        args: [...gpuFlags, '--window-size=1600,1000'],
        defaultViewport: { width: 1600, height: 1000 },
        protocolTimeout: (timeoutS + 60) * 1000,
    });
    try {
        const page = await browser.newPage();
        const logs = [];
        page.on('console', (msg) => { if (/warn|error/.test(msg.type())) logs.push(msg.text().slice(0, 200)); });
        page.on('pageerror', (e) => logs.push('PAGE ERROR ' + e.message));
        await page.evaluateOnNewDocument(instrument, {
            remote,
            noCache: !!opt.nocache,
            sliceBytes: remote ? 0 : sliceBytesFromMetadata(files[1]),
        });
        if (remote && (opt.latency || opt.mbit)) {
            const cdp = await page.createCDPSession();
            const bytesPerSecond = opt.mbit ? (Number(opt.mbit) * 1e6) / 8 : -1;
            await cdp.send('Network.enable');
            await cdp.send('Network.emulateNetworkConditions', {
                offline: false,
                latency: Number(opt.latency ?? 0),
                downloadThroughput: bytesPerSecond,
                uploadThroughput: bytesPerSecond,
            });
        }

        const settled = (needLoading) => page.waitForFunction((needLoading, remote) => {
            const m = window.__bench;
            const last = m.status.length ? m.status[m.status.length - 1][1] : '';
            const sawLoading = m.status.some(([, t]) => /^Loading/.test(t));
            // A remote volume fetches YZ at full resolution only once the user touches that view.
            const sharp = remote ? m.xySharp > 0 && m.xzSharp > 0 : m.allSharp > 0;
            return sharp && last === '' && (!needLoading || sawLoading);
        }, { timeout: timeoutS * 1000, polling: 250 }, needLoading, remote);

        if (remote) {
            // A leading slash is optional (Git Bash rewrites "/x" arguments into Windows paths).
            const vxlUrl = /^https?:/.test(opt.vxl) ? opt.vxl : '/' + opt.vxl.replace(/^\/+/, '');
            await page.goto(`${origin}/?vxl=${encodeURIComponent(vxlUrl)}`, { waitUntil: 'domcontentloaded' });
            await settled(false).catch(() => logs.push('TIMEOUT waiting for full resolution'));
        } else {
            await page.goto(`${origin}/`, { waitUntil: 'load' });
            // The file handler is attached after WebGPU init.
            await page.waitForFunction(() => getComputedStyle(document.getElementById('ct3DView')).display === 'grid', { timeout: 30000 });
            await (await page.$('#fileInput')).uploadFile(...files);
            await settled(true).catch(() => logs.push('TIMEOUT waiting for load'));
        }
        await new Promise(resolve => setTimeout(resolve, 500));
        const m = await page.evaluate(() => window.__bench);

        const result = { firstImage: Math.round(m.firstImage), xySharp: Math.round(m.xySharp) };
        if (remote) result.xzSharp = Math.round(m.xzSharp);
        else result.allSharp = Math.round(m.allSharp);
        if (remote) {
            const before = (t) => m.fetches.filter(f => f.start <= t);
            const mb = (list) => +(list.reduce((sum, f) => sum + f.bytes, 0) / 2 ** 20).toFixed(1);
            result.reqToFirst = before(m.firstImage).length;
            result.mbToFirst = mb(before(m.firstImage).filter(f => f.end && f.end <= m.firstImage + 1));
            result.reqToXySharp = before(m.xySharp).length;
            result.mbToXySharp = mb(before(m.xySharp));
            result.mbToXzSharp = mb(before(m.xzSharp));
            if (opt.scroll) {
                // Scroll XY by n slices, then time until the view is sharp again.
                const n = Number(opt.scroll);
                const box = await (await page.$('#canvasXY')).boundingBox();
                await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
                const fetchesBefore = m.fetches.length;
                const started = Date.now();
                for (let i = 0; i < n; i++) await page.mouse.wheel({ deltaY: 100 });
                await page.waitForFunction(() => {
                    const el = document.getElementById('lowresXY');
                    return !el?.classList.contains('visible');
                }, { timeout: timeoutS * 1000, polling: 'raf' }).catch(() => logs.push('TIMEOUT after scroll'));
                result.scrollSharp = Date.now() - started;
                const after = await page.evaluate(() => window.__bench.fetches);
                result.scrollReq = after.length - fetchesBefore;
                result.scrollMb = mb(after.slice(fetchesBefore));
            }
        } else {
            const lastLoading = [...m.status].reverse().find(([, t]) => /^Loading/.test(t));
            const afterLoading = m.status.find(([ts, t]) => lastLoading && ts >= lastLoading[0] && !/^Loading/.test(t));
            result.loaded = afterLoading ? afterLoading[0] : null;
            result.ready3D = m.status.length ? m.status[m.status.length - 1][0] : null;
            result.readGB = +(m.readBytes / 2 ** 30).toFixed(2);
        }
        result.longTaskMax = Math.round(m.longTaskMax);
        if (logs.length) result.logs = logs.slice(0, 4);
        if (opt.verbose) {
            result.status = m.status;
            result.fetches = m.fetches.slice(0, 12).map(f => `${f.start}-${f.end}ms ${(f.bytes / 2 ** 20).toFixed(1)}MB${f.aborted ? " aborted" : ""}`);
        }
        return result;
    } finally {
        await browser.close();
    }
}

const builds = [];
if (typeof opt['base-dist'] === 'string') builds.push({ name: 'base', dist: path.resolve(opt['base-dist']) });
builds.push({ name: 'new ', dist: typeof opt.dist === 'string' ? path.resolve(opt.dist) : path.join(repoRoot, 'dist') });
for (const build of builds) {
    if (!fs.existsSync(path.join(build.dist, 'index.html'))) {
        console.error(`No build in ${build.dist} (run "npm run build" first).`);
        process.exit(1);
    }
    build.server = await serve({ dist: build.dist, data: path.join(repoRoot, 'testdata') });
    build.results = [];
}

try {
    for (let round = 1; round <= rounds; round++) {
        for (const build of builds) {
            await new Promise(resolve => setTimeout(resolve, 4000)); // let the machine settle between runs
            const result = await runOnce(build.server.origin);
            build.results.push(result);
            console.log(`round ${round} ${build.name}`, JSON.stringify(result));
        }
    }
    console.log('\nms, min-max over rounds:');
    for (const build of builds) {
        const keys = Object.keys(build.results[0]).filter(k => typeof build.results[0][k] === 'number');
        console.log(build.name, keys.map((k) => {
            const values = build.results.map(r => r[k]).filter(v => v != null);
            return `${k} ${Math.min(...values)}-${Math.max(...values)}`;
        }).join(' | '));
    }
} finally {
    for (const build of builds) build.server.close();
}
