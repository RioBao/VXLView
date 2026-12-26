/**
 * Checks that the WebGL fallback draws the same pictures as WebGPU: opens a
 * local file in both, goes through the 3D modes, segmentation and rotation,
 * and compares each view. The surface may differ slightly, because the WebGL
 * shader doesn't darken gaps.
 *
 *   npm run build
 *   node tools/bench/verify-webgl.mjs <raw> <metadata> [--out=<dir>]
 */
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const args = process.argv.slice(2);
const files = args.filter(a => !a.startsWith('--'));
if (files.length < 2) {
    console.error('Usage: verify-webgl.mjs <raw> <metadata> [--out=<dir>]');
    process.exit(1);
}
const outDir = args.find(a => a.startsWith('--out='))?.slice(6) ?? fs.mkdtempSync(path.join(os.tmpdir(), 'vxl-webgl-'));
fs.mkdirSync(outDir, { recursive: true });
const chromePath = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const VIEWS = ['canvasXY', 'canvasXZ', 'canvasYZ', 'canvas3D'];
/** Largest accepted mean difference per pixel, in grey levels of 255. */
const LIMIT = { canvasXY: 0.1, canvasXZ: 0.1, canvasYZ: 0.1, canvas3D: 0.1, 'surface/canvas3D': 1 };

const select = (page, selector, value) => page.$eval(selector, (el, v) => {
    el.value = v;
    el.dispatchEvent(new Event('change', { bubbles: true }));
}, value);
const click = (page, selector) => page.$eval(selector, el => el.click());

/** Each step changes the view; all views are captured after it. */
const STEPS = {
    mip: async () => {},
    minip: page => select(page, '#renderModeSelect', '1'),
    average: page => select(page, '#renderModeSelect', '2'),
    surface: page => select(page, '#renderModeSelect', '3'),
    threshold: async (page) => {
        await select(page, '#renderModeSelect', '0');
        await page.keyboard.press('s');
        await click(page, '#segmentationAddRoiBtn');
        await click(page, '#segToolThresholdBtn');
        await click(page, '#segSliceRadiusMaxBtn');
        const [min, max] = await page.$eval('#segThresholdRangeMin', el => [Number(el.min), Number(el.max)]);
        await select(page, '#segThresholdMin', String(min + (max - min) * 0.6));
        await select(page, '#segThresholdMax', String(max));
        await click(page, '#segThresholdApplyBtn');
        await page.waitForFunction(() => Number((document.getElementById('segStatsVoxels').textContent ?? '').replace(/\D/g, '')) > 0
            && document.getElementById('segToolProgressRow').hidden, { timeout: 20000 });
    },
    brush: async (page) => {
        await click(page, '#segToolBrushBtn');
        const voxels = () => page.$eval('#segStatsVoxels', el => el.textContent);
        const before = await voxels();
        const box = await (await page.$('#canvasXY')).boundingBox();
        // Near the top edge, clear of the tool panel.
        await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.12);
        await page.mouse.down();
        await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.12, { steps: 8 });
        await page.mouse.up();
        await page.mouse.move(2, 2);
        await page.waitForFunction(v => document.getElementById('segStatsVoxels').textContent !== v, { timeout: 10000 }, before);
    },
};

async function run(useWebGL) {
    const server = await serve({ dist: path.join(repoRoot, 'dist') });
    const browser = await puppeteer.launch({
        executablePath: chromePath,
        headless: 'new',
        args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=d3d11'],
        defaultViewport: { width: 1600, height: 1000 },
    });
    try {
        const page = await browser.newPage();
        const problems = [];
        page.on('pageerror', e => problems.push(e.message));
        page.on('console', msg => { if (msg.type() === 'error' || /GL|WebGPU.*(error|invalid)/i.test(msg.text())) problems.push(msg.text()); });
        if (useWebGL) await page.evaluateOnNewDocument(() => Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined }));
        await page.goto(server.origin, { waitUntil: 'load' });
        await page.waitForFunction(() => getComputedStyle(document.getElementById('ct3DView')).display === 'grid');
        await (await page.$('#fileInput')).uploadFile(...files);
        await page.waitForFunction(() => document.getElementById('fileName').textContent !== 'No file loaded'
            && document.getElementById('resolution3DStatus').textContent === '');
        const shots = {};
        for (const [step, act] of Object.entries(STEPS)) {
            await act(page);
            await new Promise(resolve => setTimeout(resolve, 1500));
            // Only the canvases: panels and badges move and fade on their own.
            const style = await page.addStyleTag({ content: 'body * { visibility: hidden !important } .viewport-canvas { visibility: visible !important }' });
            for (const id of VIEWS) {
                const png = await (await page.$(`#${id}`)).screenshot({ type: 'png', encoding: 'base64' });
                shots[`${step}/${id}`] = png;
                fs.writeFileSync(path.join(outDir, `${step}-${id}-${useWebGL ? 'webgl' : 'webgpu'}.png`), png, 'base64');
            }
            await style.evaluate(el => el.remove());
        }
        return { shots, problems };
    } finally {
        await browser.close();
        server.close();
    }
}

/** Mean absolute difference per colour channel, decoded in a browser page. */
async function compare(pairs) {
    const browser = await puppeteer.launch({ executablePath: chromePath, headless: 'new' });
    try {
        const page = await browser.newPage();
        const result = {};
        for (const [name, a, b] of pairs) {
            result[name] = await page.evaluate(async (...pngs) => {
                const [p, q] = await Promise.all(pngs.map(async (png) => {
                    const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${png}`)).blob());
                    const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d');
                    ctx.drawImage(bitmap, 0, 0);
                    return ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
                }));
                if (p.length !== q.length) return Infinity;
                let sum = 0;
                for (let i = 0; i < p.length; i++) sum += Math.abs(p[i] - q[i]);
                return sum / (p.length * 0.75); // alpha never differs
            }, a, b);
        }
        return result;
    } finally {
        await browser.close();
    }
}

const [webgpu, webgl] = await Promise.all([run(false), run(true)]);
const diffs = await compare(Object.keys(webgpu.shots).map(name => [name, webgpu.shots[name], webgl.shots[name]]));
let ok = true;
for (const [name, diff] of Object.entries(diffs)) {
    const pass = diff <= (LIMIT[name] ?? LIMIT[name.split('/')[1]]);
    ok &&= pass;
    console.log(`${pass ? 'ok  ' : 'FAIL'} ${name.padEnd(22)} mean difference ${diff.toFixed(3)}`);
}
console.log('problems   ', JSON.stringify({ webgpu: webgpu.problems, webgl: webgl.problems }));
console.log(`screenshots: ${outDir}`);
process.exit(ok ? 0 : 1);
