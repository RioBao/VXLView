import { WebGPUUnavailableError, type WebGPUUnavailableReason } from '../gpu/WebGPUContext.js';

interface ErrorCopy {
    title: string;
    summary: string;
    steps: string[];
}

const GPU_COPY: Record<WebGPUUnavailableReason, ErrorCopy> = {
    'insecure-context': {
        title: 'Secure connection required',
        summary: 'This page was opened over plain HTTP. Browsers only enable WebGPU, '
            + 'which the viewer needs for rendering, on HTTPS pages.',
        steps: [
            'Open the same address starting with https:// instead of http://.',
            'If you host the viewer yourself, serve it over HTTPS (or from localhost for testing).',
        ],
    },
    'no-api': {
        title: 'This browser cannot show 3D graphics',
        summary: 'The viewer needs WebGPU or WebGL 2 for rendering. This browser either does not include them '
            + 'or they have been turned off, for example by an organization policy.',
        steps: [
            'Use a current version of Chrome or Edge (113 or newer), Firefox (141 or newer on Windows) or Safari (26 or newer).',
            'On a managed PC, ask your IT team whether WebGPU and WebGL are disabled by browser policy.',
        ],
    },
    'no-adapter': {
        title: 'No graphics adapter available',
        summary: 'Neither WebGPU nor WebGL 2 could find a graphics processor to use. '
            + 'This is common on virtual desktops (VDI), remote desktop sessions, and PCs where '
            + 'graphics acceleration is turned off or the graphics driver is blocked.',
        steps: [
            'Check that "Use graphics acceleration when available" is on in the browser\'s System settings, then restart the browser.',
            'If you are on a virtual or remote desktop, try opening the link on a local PC instead.',
            'Ask your IT team to check chrome://gpu (or edge://gpu) and send them the details below.',
        ],
    },
    'device-failed': {
        title: 'Graphics adapter could not be started',
        summary: 'A graphics processor was found, but the browser was unable to start it. '
            + 'This is usually caused by an outdated graphics driver or the GPU being busy or out of memory.',
        steps: [
            'Close other tabs or applications that use a lot of graphics memory, then reload.',
            'Restart the browser, and update the graphics driver if possible.',
            'If it keeps happening, send the details below to your IT team.',
        ],
    },
};

const GENERIC_COPY: ErrorCopy = {
    title: 'The viewer could not start',
    summary: 'An unexpected error occurred while starting the viewer.',
    steps: [
        'Reload the page.',
        'If it keeps happening, send the details below to whoever provided this link.',
    ],
};

/**
 * Replace the app with a full-page explanation of why it could not start,
 * what the user can try, and copyable diagnostics for their IT team.
 */
export function showStartupError(err: unknown): void {
    const page = document.getElementById('webgpu-error');
    const container = document.querySelector('.container') as HTMLElement | null;
    if (container) container.style.display = 'none';
    if (!page) return;

    const copy = err instanceof WebGPUUnavailableError ? GPU_COPY[err.reason] : GENERIC_COPY;

    const title = document.createElement('h2');
    title.textContent = copy.title;

    const summary = document.createElement('p');
    summary.textContent = copy.summary;

    const stepsHeading = document.createElement('h3');
    stepsHeading.textContent = 'What you can try';
    const steps = document.createElement('ul');
    for (const step of copy.steps) {
        const li = document.createElement('li');
        li.textContent = step;
        steps.appendChild(li);
    }

    const details = document.createElement('pre');
    details.className = 'webgpu-error-details';
    details.textContent = buildDiagnostics(err);

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'webgpu-error-copy';
    copyBtn.textContent = 'Copy details';
    copyBtn.addEventListener('click', () => {
        void copyDiagnostics(details, copyBtn);
    });

    const detailsHeading = document.createElement('h3');
    detailsHeading.textContent = 'Details for your IT team';

    const card = document.createElement('div');
    card.className = 'webgpu-error-card';
    card.append(title, summary, stepsHeading, steps, detailsHeading, details, copyBtn);

    page.replaceChildren(card);
    page.style.display = 'flex';
}

function buildDiagnostics(err: unknown): string {
    const lines = [
        `Problem: ${err instanceof WebGPUUnavailableError ? err.reason : 'startup-error'}`,
        `Message: ${err instanceof Error ? err.message : String(err)}`,
        `Browser: ${navigator.userAgent}`,
        `Secure context: ${window.isSecureContext ? 'yes' : 'no'}`,
        `WebGPU API: ${'gpu' in navigator && navigator.gpu ? 'present' : 'missing'}`,
    ];
    if (err instanceof WebGPUUnavailableError && err.adapterDescription) {
        lines.push(`Adapter: ${err.adapterDescription}`);
    }
    // Omit the query string: it can hold dataset URLs or share links.
    lines.push(`Page: ${location.origin}${location.pathname}`);
    lines.push(`Time: ${new Date().toISOString()}`);
    return lines.join('\n');
}

async function copyDiagnostics(details: HTMLElement, button: HTMLButtonElement): Promise<void> {
    try {
        await navigator.clipboard.writeText(details.textContent ?? '');
        button.textContent = 'Copied';
    } catch {
        // The Clipboard API is unavailable on HTTP pages; select the text instead.
        const range = document.createRange();
        range.selectNodeContents(details);
        const selection = window.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        button.textContent = 'Press Ctrl+C to copy';
    }
}
