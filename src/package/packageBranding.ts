import type { CoverConfig, PackageBranding } from './PackageManifest.js';

/** Under the app base, so it also resolves when hosted in a subfolder. */
const LOGO_URL = `${import.meta.env.BASE_URL}package-logo.png`;
const DEFAULT_REPORT_TITLE = 'Inspection Package';

export interface PackageBrandingBundle {
    branding: PackageBranding;
    cover: CoverConfig;
    logoFile?: File;
}

/** The name, cover page and logo that exported and shared packages carry. */
export async function loadPackageBranding(reportTitle: string): Promise<PackageBrandingBundle> {
    return {
        branding: {
            companyName: 'VXL View',
            reportTitle: reportTitle.trim() || DEFAULT_REPORT_TITLE,
            tagline: 'Instant industrial CT viewer',
            primaryColor: '#4a9eff',
        },
        cover: {
            enabled: true,
            summary: 'An inspection dataset, ready to explore in your browser.',
            startLabel: 'Launch Viewer',
        },
        logoFile: await fetchLogo(),
    };
}

/** A package without a logo is still valid, so a failed fetch must not stop the export. */
async function fetchLogo(): Promise<File | undefined> {
    try {
        const resp = await fetch(LOGO_URL);
        if (!resp.ok) return undefined;
        return new File([await resp.blob()], 'logo.png', { type: 'image/png' });
    } catch (err) {
        console.warn('[Package] Failed to load the package logo:', err);
        return undefined;
    }
}
