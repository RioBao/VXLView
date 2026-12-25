/**
 * Regression check for load-path changes: after loading the same local file,
 * the three slice views must render identically in a baseline build and the
 * current build, and again when the current build re-opens the file (for
 * files over 2 GB that second open comes from the brick cache).
 *
 *   node tools/bench/verify-views.mjs <raw> <metadata> --base-dist=<dir> [--out=<dir>]
 *
 * Screenshots are written to --out (default: a temp folder). A handful of
 * differing pixels in a canvas corner come from the fading LOW-RES badge.
 */
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const args = process.argv.slice(2);
const [raw, meta] = args.filter(a => !a.startsWith('--'));
const flag = (name) => args.find(a => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const baseDist = flag('base-dist');
if (!raw || !meta || !baseDist) {
    console.error('Usage: verify-views.mjs <raw> <metadata> --base-dist=<dir> [--out=<dir>]');
    process.exit(1);
}
const outDir = flag('out') ?? fs.mkdtempSync(path.join(os.tmpdir(), 'vxl-verify-'));
fs.mkdirSync(outDir, { recursive: true });
const chromePath = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const VIEWS = ['canvasXY', 'canvasXZ', 'canvasYZ'];

async function openFile(page, origin) {
    await page.goto(`${origin}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => getComputedStyle(document.getElementById('ct3DView')).display === 'grid', { timeout: 30000 });
    await (await page.$('#fileInput')).uploadFile(raw, meta);
}

/** Wait until every view is at full resolution and 3D is ready. */
async function settled(page, logs, waitForCacheCopy) {
    await page.waitForFunction(() => {
        const lowRes = ['lowresXY', 'lowresXZ', 'lowresYZ'].some(id => document.getElementById(id)?.classList.contains('visible'));
        const status = document.getElementById('resolution3DStatus')?.textContent ?? '';
        const name = document.getElementById('fileName')?.textContent ?? '';
        return name !== 'No file loaded' && status === '' && !lowRes;
    }, { timeout: 300000, polling: 500 });
    if (waitForCacheCopy) {
        const started = Date.now();
        while (!logs.some(l => /copy of .* complete|Brick cache off/.test(l)) && Date.now() - started < 30000) {
            await new Promise(resolve => setTimeout(resolve, 250));
        }
    }
    await new Promise(resolve => setTimeout(resolve, 2500)); // badge fade-out
}

async function capture(page, tag) {
    const hashes = {};
    for (const id of VIEWS) {
        const png = await (await page.$('#' + id)).screenshot({ type: 'png' });
        fs.writeFileSync(path.join(outDir, `${tag}-${id}.png`), png);
        hashes[id] = crypto.createHash('sha1').update(png).digest('hex').slice(0, 12);
    }
    await page.screenshot({ path: path.join(outDir, `${tag}-full.png`) });
    return hashes;
}

async function session(dist, tag, reopen) {
    const server = await serve({ dist });
    const browser = await puppeteer.launch({
        executablePath: chromePath,
        headless: 'new',
        args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=d3d11', '--window-size=1600,1000'],
        defaultViewport: { width: 1600, height: 1000 },
        protocolTimeout: 400000,
    });
    try {
        const page = await browser.newPage();
        const logs = [];
        page.on('console', msg => logs.push(msg.text()));
        page.on('pageerror', e => logs.push('PAGE ERROR ' + e.message));
        await openFile(page, server.origin);
        await settled(page, logs, reopen);
        const result = { first: await capture(page, tag) };
        if (reopen) {
            logs.length = 0;
            await openFile(page, server.origin);
            await new Promise(resolve => setTimeout(resolve, 1500));
            await settled(page, logs, false);
            result.fromCache = logs.some(l => /reusing the copy/.test(l));
            result.reopen = await capture(page, `${tag}-reopen`);
        }
        result.problems = logs.filter(l => /PAGE ERROR|fail|error/i.test(l)).slice(0, 5);
        return result;
    } finally {
        await browser.close();
        server.close();
    }
}

const base = await session(path.resolve(baseDist), 'base', false);
const next = await session(path.join(repoRoot, 'dist'), 'new', true);
const same = (a, b) => VIEWS.every(id => a[id] === b[id]);
console.log('base      ', JSON.stringify(base.first));
console.log('new       ', JSON.stringify(next.first));
console.log('new reopen', JSON.stringify(next.reopen), next.fromCache ? '(from brick cache)' : '(no brick cache used)');
console.log('problems  ', JSON.stringify([...base.problems, ...next.problems]));
console.log(`new == base: ${same(base.first, next.first)} | reopen == base: ${same(base.first, next.reopen)}`);
console.log(`screenshots: ${outDir}`);
process.exit(same(base.first, next.first) && same(base.first, next.reopen) ? 0 : 1);
