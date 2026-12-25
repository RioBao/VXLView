import type { InspectionNote, ViewSnapshot } from '../inspection/InspectionTypes.js';

export interface PackageBranding {
    companyName: string;
    reportTitle: string;
    tagline?: string;
    primaryColor?: string;
    logoPath?: string;
    logoUrl?: string;   // pre-signed URL (takes precedence over logoPath)
}

export interface CoverConfig {
    enabled: boolean;
    summary?: string;
    disclaimer?: string;
    startLabel?: string;
}

export interface RoiRef {
    id: string;
    label: string;
    color: string;
    /** Local/relative path — at least one of vxlPath|vxlUrl required.
     *  vxlUrl supports HTTP Range streaming, though current loaders fetch the full file. */
    vxlPath?: string;
    /** Pre-signed absolute URL (takes precedence over vxlPath). */
    vxlUrl?: string;
    description?: string;   // free text carried from ROIEntry
    createdAt?: string;     // ISO 8601 carried from ROIEntry
}

export interface InspectionPackageManifest {
    format: 'vxl-inspection-package-v1';
    packageVersion: number;
    createdAt: string;
    expiresAt?: string;  // ISO 8601 — advisory only, real enforcement is S3 URL expiry
    branding: PackageBranding;
    cover?: CoverConfig;
    volume: {
        vxlPath?: string;  // local/relative — at least one of vxlPath|vxlUrl required
        vxlUrl?: string;   // pre-signed absolute URL (takes precedence)
        dims: [number, number, number];
        spacing: [number, number, number];
        dtype: string;
    };
    initialViewState: ViewSnapshot;
    notes: InspectionNote[];
    rois?: RoiRef[];
}

export function validateManifest(raw: unknown): InspectionPackageManifest {
    if (typeof raw !== 'object' || raw === null) {
        throw new Error('Manifest must be a JSON object');
    }
    const obj = raw as Record<string, unknown>;

    if (obj['format'] !== 'vxl-inspection-package-v1') {
        throw new Error(
            `Unsupported manifest format: "${String(obj['format'])}" (expected "vxl-inspection-package-v1")`,
        );
    }
    if (typeof obj['packageVersion'] !== 'number') {
        throw new Error('Manifest missing required field: packageVersion');
    }
    if (typeof obj['createdAt'] !== 'string') {
        throw new Error('Manifest missing required field: createdAt');
    }
    if ('expiresAt' in obj && typeof obj['expiresAt'] !== 'string') {
        throw new Error('expiresAt must be a string if present');
    }

    const branding = obj['branding'];
    if (typeof branding !== 'object' || branding === null) {
        throw new Error('Manifest missing required field: branding');
    }
    const b = branding as Record<string, unknown>;
    if (typeof b['companyName'] !== 'string') throw new Error('branding.companyName must be a string');
    if (typeof b['reportTitle'] !== 'string') throw new Error('branding.reportTitle must be a string');
    if ('tagline' in b && typeof b['tagline'] !== 'string') throw new Error('branding.tagline must be a string if present');

    if ('cover' in obj) {
        const cover = obj['cover'];
        if (typeof cover !== 'object' || cover === null) {
            throw new Error('cover must be an object if present');
        }
        const c = cover as Record<string, unknown>;
        if (typeof c['enabled'] !== 'boolean') throw new Error('cover.enabled must be a boolean');
        if ('summary' in c && typeof c['summary'] !== 'string') throw new Error('cover.summary must be a string if present');
        if ('disclaimer' in c && typeof c['disclaimer'] !== 'string') throw new Error('cover.disclaimer must be a string if present');
        if ('startLabel' in c && typeof c['startLabel'] !== 'string') throw new Error('cover.startLabel must be a string if present');
    }

    const volume = obj['volume'];
    if (typeof volume !== 'object' || volume === null) {
        throw new Error('Manifest missing required field: volume');
    }
    const v = volume as Record<string, unknown>;
    if (typeof v['vxlPath'] !== 'string' && typeof v['vxlUrl'] !== 'string') {
        throw new Error('volume must have at least one of vxlPath or vxlUrl');
    }
    if (!Array.isArray(v['dims']) || v['dims'].length !== 3) throw new Error('volume.dims must be [nx, ny, nz]');
    if (!Array.isArray(v['spacing']) || v['spacing'].length !== 3) throw new Error('volume.spacing must be [sx, sy, sz]');
    if (typeof v['dtype'] !== 'string') throw new Error('volume.dtype must be a string');

    if (typeof obj['initialViewState'] !== 'object' || obj['initialViewState'] === null) {
        throw new Error('Manifest missing required field: initialViewState');
    }
    if (!Array.isArray(obj['notes'])) {
        throw new Error('Manifest missing required field: notes (must be an array)');
    }

    // Validate ROI refs if present
    if (Array.isArray(obj['rois'])) {
        const rois = obj['rois'] as unknown[];
        for (let i = 0; i < rois.length; i++) {
            const roi = rois[i] as Record<string, unknown>;
            if (typeof roi['vxlPath'] !== 'string' && typeof roi['vxlUrl'] !== 'string') {
                throw new Error(`rois[${i}] must have at least one of vxlPath or vxlUrl`);
            }
        }
    }

    return raw as InspectionPackageManifest;
}
