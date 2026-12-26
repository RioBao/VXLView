/**
 * Measures the 3D views in headless Chrome on the real GPU: load time, frames
 * per second while turning the volume, time until the sharp picture, GPU
 * memory, and with a phantom from make-phantom.mjs how many of its known
 * defects can be seen.
 *
 *   npm run build
 *   npm run bench:3d -- <raw> <metadata> [--views=0,1,2,3] [--level=<grey value>] [--mid]
 *       [--no-speed] [--plain=<raw of the same phantom without defects>] [--dist=<build>] [--out=<dir>]
 *
 * --level sets the Surface threshold instead of the automatic one. A defect
 * counts as seen if the picture differs there from the defect-free phantom.
 */
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';
import { CameraOrientation } from '../../src/gpu/CameraOrientation.ts';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const args = process.argv.slice(2);
const files = args.filter(a => !a.startsWith('--'));
const flag = name => args.find(a => a.startsWith(`--${name}=`))?.slice(name.length + 3);
if (files.length < 2) {
    console.error('Usage: render-bench.mjs <raw> <metadata> [--views=0,1,2,3] [--level=<grey value>] [--mid] [--plain=<raw>] [--dist=<build>] [--out=<dir>]');
    process.exit(1);
}
const dist = flag('dist') ?? path.join(repoRoot, 'dist');
const views = (flag('views') ?? '0,1,2,3').split(',');
const NAMES = { 0: 'Brightest', 1: 'Darkest', 2: 'X-ray', 3: 'Surface' };
const TURN_MS = 1500;
/** Difference, of 255 grey levels, that counts as seen. */
const SEEN = 8;
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

/** Runs in the page before the app: records every GPU submission and texture. */
function instrument() {
    const log = window.gpuLog = { frames: [], bytes: 0, pending: 0 };
    const texelBytes = { r16float: 2, rg16float: 4, r8uint: 1, rgba8unorm: 4, r32float: 4 };
    const { createTexture } = GPUDevice.prototype;
    GPUDevice.prototype.createTexture = function (descriptor) {
        const texture = createTexture.call(this, descriptor);
        const bytes = [...descriptor.size].reduce((a, b) => a * b, 1) * (texelBytes[descriptor.format] ?? 4);
        const destroy = texture.destroy.bind(texture);
        let alive = true;
        log.bytes += bytes;
        texture.destroy = () => { if (alive) log.bytes -= bytes; alive = false; destroy(); };
        return texture;
    };
    const { submit } = GPUQueue.prototype;
    GPUQueue.prototype.submit = function (buffers) {
        const frame = { start: performance.now(), end: 0 };
        submit.call(this, buffers);
        log.pending++;
        this.onSubmittedWorkDone().then(() => { frame.end = performance.now(); log.pending--; log.frames.push(frame); });
    };
}

async function open(browser, server, [raw, meta]) {
    const page = await browser.newPage();
    page.on('pageerror', e => console.log('page error:', e.message));
    page.on('console', msg => { if (msg.type() === 'error') console.log('console:', msg.text()); });
    await page.evaluateOnNewDocument(instrument);
    await page.goto(server.origin, { waitUntil: 'load' });
    await page.waitForFunction(() => getComputedStyle(document.getElementById('ct3DView')).display === 'grid');
    const start = performance.now();
    await (await page.$('#fileInput')).uploadFile(raw, meta);
    await page.waitForFunction(() => document.getElementById('fileName').textContent !== 'No file loaded'
        && document.getElementById('resolution3DStatus').textContent === '', { timeout: 240000 });
    const loadMs = performance.now() - start;
    await page.$eval('#canvas3D', el => el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })));
    await quiet(page);
    if (args.includes('--mid')) {
        const midStart = performance.now();
        await set(page, '#resolution3DSelect', 'mid', 'change');
        await page.waitForFunction(() => /\bMid\b/.test(document.getElementById('resolutionChipText').textContent)
            && document.getElementById('resolution3DStatus').textContent === '', { timeout: 240000 });
        console.log(`mid resolution ready after ${((performance.now() - midStart) / 1000).toFixed(1)} s`);
        await quiet(page);
    }
    return { page, loadMs };
}

/** Wait until the GPU has had nothing to do for a while. */
const quiet = page => page.evaluate(async () => {
    for (let idle = 0; idle < 8; idle++) {
        const frames = window.gpuLog.frames.length;
        await new Promise(resolve => setTimeout(resolve, 50));
        if (window.gpuLog.pending > 0 || window.gpuLog.frames.length !== frames) idle = 0;
    }
});

const set = (page, selector, value, event) => page.$eval(selector, (el, v, type) => {
    el.value = v;
    el.dispatchEvent(new Event(type, { bubbles: true }));
}, value, event);

/** Milliseconds from an action until the GPU finished the first and the last frame it caused. */
async function respond(page, act) {
    const start = await page.evaluate(() => { window.gpuLog.frames = []; return performance.now(); });
    await act();
    await quiet(page);
    const ends = await page.evaluate(() => window.gpuLog.frames.map(f => f.end));
    return { first: Math.min(...ends) - start, last: Math.max(...ends) - start };
}

/** Turn the volume there and back for a while, then let go. */
const turn = page => page.evaluate(async (duration) => {
    const canvas = document.getElementById('canvas3D');
    const box = canvas.getBoundingClientRect();
    const fire = (target, type, x) => target.dispatchEvent(new MouseEvent(type, {
        bubbles: true, buttons: type === 'mouseup' ? 0 : 1, clientX: box.left + x, clientY: box.top + box.height / 2,
    }));
    window.gpuLog.frames = [];
    fire(canvas, 'mousedown', 200);
    const start = performance.now();
    let now = start;
    while (now - start < duration) {
        await new Promise(requestAnimationFrame);
        now = performance.now();
        fire(window, 'mousemove', 200 + 200 * Math.sin((now - start) / duration * Math.PI * 2));
    }
    fire(window, 'mousemove', 200);
    fire(window, 'mouseup', 200);
    const released = performance.now();
    for (let idle = 0; idle < 8; idle++) {
        const frames = window.gpuLog.frames.length;
        await new Promise(resolve => setTimeout(resolve, 50));
        if (window.gpuLog.pending > 0 || window.gpuLog.frames.length !== frames) idle = 0;
    }
    const { frames } = window.gpuLog;
    const moving = frames.filter(f => f.end <= released);
    const last = frames[frames.length - 1];
    return { fps: moving.length / (released - start) * 1000, settled: last.end - released, sharp: last.end - last.start };
}, TURN_MS);

/** The 3D canvas as shown, as grey values. */
async function picture(page, file) {
    const style = await page.addStyleTag({ content: 'body * { visibility: hidden !important } #canvas3D { visibility: visible !important }' });
    const canvas = await page.$('#canvas3D');
    const png = await canvas.screenshot({ type: 'png', encoding: 'base64' });
    await style.evaluate(el => el.remove());
    if (file) fs.writeFileSync(file, png, 'base64');
    return page.evaluate(async (data) => {
        const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
        const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d');
        context.drawImage(bitmap, 0, 0);
        const { data: rgba } = context.getImageData(0, 0, bitmap.width, bitmap.height);
        let grey = '';
        for (let i = 1; i < rgba.length; i += 4) grey += String.fromCharCode(rgba[i]);
        return { width: bitmap.width, height: bitmap.height, grey: btoa(grey) };
    }, png).then(result => ({ ...result, grey: Buffer.from(result.grey, 'base64') }));
}

/**
 * How much two pictures differ where a feature is, seen from the start camera:
 * the mean over its most visible tenth, because most of a crack is hidden
 * behind the surface it opens in.
 */
function difference({ center, size }, a, b, n) {
    const { right, up } = CameraOrientation.fromEuler(30 * Math.PI / 180, 20 * Math.PI / 180, 0);
    const scale = Math.min(a.width, a.height) * 0.75; // the square picture is centred in the canvas element
    const project = (p, axis) => p.reduce((sum, v, i) => sum + v * axis[i], 0) * scale;
    const seen = new Map();
    const steps = [-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5];
    for (const dz of steps) for (const dy of steps) for (const dx of steps) {
        const p = [dx, dy, dz].map((d, axis) => (center[axis] + 0.5 + d * size[axis]) / n - 0.5);
        const i = Math.floor(project(p, up) + a.height / 2) * a.width + Math.floor(project(p, right) + a.width / 2);
        seen.set(i, Math.abs(a.grey[i] - b.grey[i]));
    }
    const top = [...seen.values()].sort((x, y) => y - x).slice(0, Math.ceil(seen.size / 10));
    return top.reduce((sum, v) => sum + v, 0) / top.length;
}

async function show(page, view) {
    const time = await respond(page, () => set(page, '#renderModeSelect', view, 'change'));
    if (view === '3' && flag('level')) await set(page, '#view3DSlider', flag('level'), 'input');
    await quiet(page);
    return time;
}

const server = await serve({ dist });
const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: 'new',
    args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=d3d11'],
    defaultViewport: { width: 1920, height: 1080 },
});
try {
    const plain = flag('plain');
    const pictures = {}; // of the defect-free phantom, taken first so only one volume is open while measuring
    if (plain) {
        const { page } = await open(browser, server, [plain, plain.replace(/\.raw$/i, '.json')]);
        for (const view of views) {
            await show(page, view);
            pictures[view] = await picture(page);
        }
        await page.close();
    }

    const { page, loadMs } = await open(browser, server, files);
    const out = flag('out');
    if (out) fs.mkdirSync(out, { recursive: true });
    console.log(`3D ready after ${(loadMs / 1000).toFixed(1)} s, ${Math.round(await page.evaluate(() => window.gpuLog.bytes) / 1e6)} MB of textures, ${await page.$eval('#resolutionChipText', el => el.textContent)}`);
    const features = plain ? JSON.parse(fs.readFileSync(files[0].replace(/\.raw$/i, '.features.json'), 'utf8')) : [];
    const { dimensions } = plain ? JSON.parse(fs.readFileSync(files[1], 'utf8')) : {};
    const seen = {};
    for (const view of views) {
        await show(page, view);
        const shown = await picture(page, out && path.join(out, `${NAMES[view]}.png`));
        if (plain) seen[NAMES[view]] = features.map(f => difference(f, shown, pictures[view], dimensions[0]) >= SEEN);
        if (args.includes('--no-speed')) continue;
        const { fps, settled, sharp } = await turn(page);
        let line = `${NAMES[view].padEnd(10)} turning ${fps.toFixed(0).padStart(3)} fps | sharp ${settled.toFixed(0).padStart(4)} ms after letting go, frame of ${sharp.toFixed(0).padStart(3)} ms`;
        const slider = await page.$('#view3DSlider');
        if (slider) {
            const value = await slider.evaluate(el => Number(el.value) + (Number(el.max) - Number(el.min)) * 0.02);
            const { first, last } = await respond(page, () => set(page, '#view3DSlider', String(value), 'input'));
            line += ` | slider: ${first.toFixed(0)} ms, sharp ${last.toFixed(0)} ms`;
        }
        console.log(line);
        // Undo the turn's rounding and the slider for the next view.
        await page.keyboard.press('r');
        await quiet(page);
        if (!await page.$eval('#canvas3D', el => el.clientHeight > 700)) {
            await page.$eval('#canvas3D', el => el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })));
            await quiet(page);
        }
    }
    if (plain) {
        const kinds = [...new Set(features.map(f => f.kind))];
        const columns = Object.keys(seen);
        console.log(`\n${'defects seen'.padEnd(16)}${[...columns, 'any view'].map(c => c.padStart(11)).join('')}`);
        for (const kind of kinds) {
            const of = features.flatMap((f, i) => f.kind === kind ? [i] : []);
            const counts = [...columns.map(c => of.filter(i => seen[c][i]).length), of.filter(i => columns.some(c => seen[c][i])).length];
            console.log(kind.padEnd(16) + counts.map(c => `${c}/${of.length}`.padStart(11)).join(''));
        }
    }
} finally {
    await browser.close();
    server.close();
}
