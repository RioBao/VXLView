/**
 * Modal "loading / error / warning" overlay used during volume loads, package
 * imports, and async failures. All four states share the same DOM slot
 * (#loadingOverlay) inside the supplied container — calling any show* method
 * replaces whatever was there.
 *
 * Messages are always inserted as text: they can carry URLs from query params
 * or server responses, so they must never be parsed as HTML.
 */
export class LoadingOverlay {
    constructor(private readonly container: HTMLElement) {}

    showLoading(text: string): void {
        const overlay = this.createOverlay();
        const spinner = document.createElement('div');
        spinner.className = 'loading-spinner';
        const label = document.createElement('div');
        label.className = 'loading-text';
        label.id = 'loadingText';
        label.textContent = text;
        overlay.append(spinner, label);
        this.container.appendChild(overlay);
    }

    update(text: string): void {
        const el = document.getElementById('loadingText');
        if (el) el.textContent = text;
    }

    hide(): void {
        document.getElementById('loadingOverlay')?.remove();
    }

    showError(message: string): void {
        this.showNotice('#ff6b6b', 'Failed to load file', message, '400px');
    }

    showWarning(title: string, message: string): void {
        this.showNotice('#fbbf24', title, message, '420px');
    }

    private createOverlay(): HTMLDivElement {
        this.hide();
        const overlay = document.createElement('div');
        overlay.className = 'loading-overlay';
        overlay.id = 'loadingOverlay';
        return overlay;
    }

    private showNotice(color: string, title: string, message: string, maxWidth: string): void {
        const overlay = this.createOverlay();

        const icon = document.createElement('div');
        icon.style.cssText = `color: ${color}; font-size: 2rem; margin-bottom: 1rem;`;
        icon.textContent = '⚠';

        const titleEl = document.createElement('div');
        titleEl.className = 'loading-text';
        titleEl.style.color = color;
        titleEl.textContent = title;

        const messageEl = document.createElement('div');
        messageEl.style.cssText = `color: #999; font-size: 0.85rem; margin-top: 0.5rem; max-width: ${maxWidth}; text-align: center;`;
        messageEl.textContent = message;

        const dismiss = document.createElement('button');
        dismiss.style.cssText = 'margin-top: 1rem; padding: 0.5rem 1rem; cursor: pointer;';
        dismiss.textContent = 'Dismiss';
        dismiss.addEventListener('click', () => overlay.remove());

        overlay.append(icon, titleEl, messageEl, dismiss);
        this.container.appendChild(overlay);
    }
}
