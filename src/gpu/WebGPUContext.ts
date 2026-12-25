/**
 * Why WebGPU could not be started. Each needs different advice: the fix for
 * an old browser (update it) is useless on a VDI session with no GPU.
 */
export type WebGPUUnavailableReason =
    | 'insecure-context'  // page served over plain HTTP; navigator.gpu is hidden
    | 'no-api'            // browser lacks WebGPU or policy disabled it
    | 'no-adapter'        // WebGPU exists but no usable GPU (VDI, blocklisted driver, HW accel off)
    | 'device-failed';    // adapter found but device creation failed

/** Thrown by WebGPUContext.create() with a reason the startup page can explain. */
export class WebGPUUnavailableError extends Error {
    constructor(
        readonly reason: WebGPUUnavailableReason,
        message: string,
        /** Vendor / architecture of the adapter, when one was found. */
        readonly adapterDescription?: string,
    ) {
        super(message);
        this.name = 'WebGPUUnavailableError';
    }
}

/**
 * Singleton manager for the WebGPU device and canvas configuration.
 */
export class WebGPUContext {
    readonly adapter: GPUAdapter;
    readonly device: GPUDevice;
    readonly preferredFormat: GPUTextureFormat;
    private _lost = false;
    private _lostMessage: string | null = null;
    private _onLost: ((message: string) => void) | null = null;
    private _supportsFloat32Filtering: boolean;

    private constructor(adapter: GPUAdapter, device: GPUDevice, preferredFormat: GPUTextureFormat, supportsFloat32Filtering: boolean) {
        this.adapter = adapter;
        this.device = device;
        this.preferredFormat = preferredFormat;
        this._supportsFloat32Filtering = supportsFloat32Filtering;

        this.device.lost.then((info) => {
            console.error(`WebGPU device lost: ${info.message} (reason: ${info.reason})`);
            this._lost = true;
            // 'destroyed' means we called destroy() ourselves — not an error to surface.
            if (info.reason === 'destroyed') return;
            this._lostMessage = info.message || 'unknown reason';
            this._onLost?.(this._lostMessage);
        });
    }

    /**
     * Called once if the device is lost unexpectedly (driver reset, GPU hang,
     * out of memory). Fires immediately if the loss already happened.
     */
    set onLost(callback: ((message: string) => void) | null) {
        this._onLost = callback;
        if (callback && this._lostMessage !== null) callback(this._lostMessage);
    }

    /** Whether the GPU device has been lost */
    get isLost(): boolean {
        return this._lost;
    }

    /** Whether the device supports hardware filtering of r32float textures */
    get supportsFloat32Filtering(): boolean {
        return this._supportsFloat32Filtering;
    }

    /**
     * Create a WebGPUContext. Throws WebGPUUnavailableError if WebGPU is not available.
     */
    static async create(): Promise<WebGPUContext> {
        if (!navigator.gpu) {
            // Browsers only expose navigator.gpu on HTTPS / localhost.
            if (!window.isSecureContext) {
                throw new WebGPUUnavailableError('insecure-context', 'WebGPU requires a secure (HTTPS) connection.');
            }
            throw new WebGPUUnavailableError('no-api', 'WebGPU is not supported in this browser.');
        }

        let adapter: GPUAdapter | null = null;
        try {
            adapter = await navigator.gpu.requestAdapter();
        } catch (err) {
            console.warn('requestAdapter() rejected:', err);
        }
        if (!adapter) {
            throw new WebGPUUnavailableError('no-adapter', 'No WebGPU graphics adapter is available.');
        }

        const wantFeatures: GPUFeatureName[] = [];
        const hasFloat32Filtering = adapter.features.has('float32-filterable');
        if (hasFloat32Filtering) {
            wantFeatures.push('float32-filterable');
        }

        let device: GPUDevice;
        try {
            device = await adapter.requestDevice({
                requiredFeatures: wantFeatures,
                requiredLimits: {
                    maxBufferSize: adapter.limits.maxBufferSize,
                    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
                },
            });
        } catch (err) {
            const info = adapter.info;
            const description = [info?.vendor, info?.architecture, info?.description]
                .filter(Boolean).join(' / ');
            throw new WebGPUUnavailableError(
                'device-failed',
                `The graphics adapter could not be started: ${err instanceof Error ? err.message : String(err)}`,
                description || undefined,
            );
        }
        const preferredFormat = navigator.gpu.getPreferredCanvasFormat();

        return new WebGPUContext(adapter, device, preferredFormat, hasFloat32Filtering);
    }

    /**
     * Configure a canvas element for WebGPU rendering.
     * Returns the GPUCanvasContext for issuing render passes.
     */
    configureCanvas(canvas: HTMLCanvasElement): GPUCanvasContext {
        const ctx = canvas.getContext('webgpu');
        if (!ctx) {
            throw new Error('Failed to get WebGPU context from canvas.');
        }

        ctx.configure({
            device: this.device,
            format: this.preferredFormat,
            alphaMode: 'premultiplied',
        });

        return ctx;
    }

    /** Release GPU resources */
    destroy(): void {
        this.device.destroy();
        this._lost = true;
    }
}
