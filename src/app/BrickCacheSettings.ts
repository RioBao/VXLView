import {
    brickCacheUsage,
    clearBrickCache,
    formatBytes,
    isBrickCacheEnabled,
    isBrickCacheSupported,
    setBrickCacheEnabled,
} from '../data/VolumeCache.js';

/**
 * "Large files" section of the About panel: turn the local brick cache on or
 * off (e.g. when disk space is limited), see how much space it uses, clear it.
 * Changes apply to files opened afterwards.
 */
export class BrickCacheSettings {
    private readonly toggle = document.getElementById('brickCacheToggle') as HTMLInputElement | null;
    private readonly usage = document.getElementById('brickCacheUsage');
    private readonly clearBtn = document.getElementById('brickCacheClearBtn') as HTMLButtonElement | null;

    constructor(signal: AbortSignal) {
        const supported = isBrickCacheSupported();
        if (this.toggle) {
            this.toggle.checked = supported && isBrickCacheEnabled();
            this.toggle.disabled = !supported;
            this.toggle.addEventListener('change', () => {
                setBrickCacheEnabled(this.toggle!.checked);
                void this.refresh();
            }, { signal });
        }
        this.clearBtn?.addEventListener('click', () => void this.clear(), { signal });
    }

    /** Update the usage line; call when the panel opens. */
    async refresh(): Promise<void> {
        if (!this.usage) return;
        if (!isBrickCacheSupported()) {
            this.usage.textContent = 'Not available in this browser.';
            if (this.clearBtn) this.clearBtn.disabled = true;
            return;
        }
        if (this.toggle) this.toggle.checked = isBrickCacheEnabled(); // may have changed in another tab
        const { count, bytes } = await brickCacheUsage();
        const state = isBrickCacheEnabled() ? 'Uses about as much space as each file.' : 'Off: large files are read directly.';
        this.usage.textContent = count > 0
            ? `${state} Stored: ${count} ${count === 1 ? 'copy' : 'copies'}, ${formatBytes(bytes)}.`
            : `${state} Nothing stored.`;
        if (this.clearBtn) this.clearBtn.disabled = count === 0;
    }

    private async clear(): Promise<void> {
        if (this.clearBtn) this.clearBtn.disabled = true;
        const { inUse } = await clearBrickCache();
        await this.refresh();
        if (inUse > 0 && this.usage) {
            this.usage.textContent += ` ${inUse} in use by an open file; it can be cleared after closing it.`;
        }
    }
}
