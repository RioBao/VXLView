import type { SliceRenderer } from '../gpu/SliceRenderer.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import type { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import type { ROIEntry } from '../segmentation/ROIModel.js';
import type { ViewAxis } from '../types.js';
import { NotesStore } from '../inspection/NotesStore.js';
import type { InspectionNote, InspectionPackagePayload, NoteAnchor, SegmentationPackageRef, ViewSnapshot } from '../inspection/InspectionTypes.js';

export interface NotesFeatureHost {
    getVolume(): VolumeData | StreamingVolumeData | NetworkVolumeData | null;
    getSliceRenderer(axis: ViewAxis): SliceRenderer | null;
    getSliceCanvas(axis: ViewAxis): HTMLCanvasElement | null;
    getSliceIndex(axis: ViewAxis): number;
    /** Offset from the centre of the 3D view as a share of its shorter side, for a point given as 0 to 1 per axis. */
    projectTo3DView(point: [number, number, number]): [number, number] | null;
    captureViewSnapshot(): ViewSnapshot;
    applyViewSnapshot(state: ViewSnapshot, options?: { animate?: boolean; durationMs?: number; restoreLayout?: boolean }): void;
    getRoiEntries(): ROIEntry[];
    getDisplayFileName(): string;
    scheduleSliceRender(): void;
    scheduleRender(): void;
    updateInteractionCursor(): void;
    /** The next click on a slice places a note. */
    onPlacementArmed(): void;
    buildSegmentationPayload(): unknown;
    importSegmentationFromPayload(payload: unknown): Promise<void>;
}

const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];

export class NotesFeature {
    private readonly store = new NotesStore();
    private editingNoteId: string | null = null;
    private pendingAnchor: NoteAnchor | null = null;
    private pendingViewState: ViewSnapshot | null = null;
    private editorOpen = false;
    private addPlacementArmed = false;
    private markersVisible = true;
    private hasShownInitialNavigationCue = false;
    private navCueTimer: number | null = null;
    private initialReviewRevealTimer: number | null = null;

    // DOM refs
    private overlay: HTMLElement | null;
    private grip: HTMLElement | null;
    private closeBtn: HTMLButtonElement | null;
    private prevBtn: HTMLButtonElement | null;
    private nextBtn: HTMLButtonElement | null;
    private listView: HTMLElement | null;
    private editorView: HTMLElement | null;
    private notesList: HTMLElement | null;
    private notesCount: HTMLElement | null;
    private addBtn: HTMLButtonElement | null;
    private markersToggle: HTMLInputElement | null;
    private noteActiveName: HTMLElement | null;
    private noteActiveBody: HTMLElement | null;
    private noteActiveEmpty: HTMLElement | null;
    private titleInput: HTMLInputElement | null;
    private bodyInput: HTMLTextAreaElement | null;
    private editorTitle: HTMLElement | null;
    private saveBtn: HTMLElement | null;
    private cancelBtn: HTMLElement | null;
    private exportBtn: HTMLElement | null;
    private importBtn: HTMLElement | null;
    private importInput: HTMLInputElement | null;
    private markerCanvases: Record<ViewAxis, HTMLCanvasElement | null>;
    private markerCanvas3D = document.getElementById('noteMark3D') as HTMLCanvasElement | null;
    private markers3DDrawn = false;
    /** Whether each marker overlay canvas currently has anything drawn on it. */
    private markersDrawn: Record<ViewAxis, boolean> = { xy: false, xz: false, yz: false };

    constructor(private readonly host: NotesFeatureHost) {
        this.overlay = document.getElementById('notesOverlay');
        this.grip = document.getElementById('notesGrip');
        this.closeBtn = document.getElementById('notesCloseBtn') as HTMLButtonElement | null;
        this.prevBtn = document.getElementById('notesPrevBtn') as HTMLButtonElement | null;
        this.nextBtn = document.getElementById('notesNextBtn') as HTMLButtonElement | null;
        this.listView = document.getElementById('notesListView');
        this.editorView = document.getElementById('notesEditorView');
        this.notesList = document.getElementById('notesList');
        this.notesCount = document.getElementById('notesCount');
        this.addBtn = document.getElementById('notesAddBtn') as HTMLButtonElement | null;
        this.markersToggle = document.getElementById('notesMarkersToggle') as HTMLInputElement | null;
        this.noteActiveName = document.getElementById('noteActiveName');
        this.noteActiveBody = document.getElementById('noteActiveBody');
        this.noteActiveEmpty = document.getElementById('noteActiveEmpty');
        this.titleInput = document.getElementById('notesTitleInput') as HTMLInputElement | null;
        this.bodyInput = document.getElementById('notesBodyInput') as HTMLTextAreaElement | null;
        this.editorTitle = document.getElementById('notesEditorTitle');
        this.saveBtn = document.getElementById('notesSaveBtn');
        this.cancelBtn = document.getElementById('notesCancelBtn');
        this.exportBtn = document.getElementById('notesExportBtn');
        this.importBtn = document.getElementById('notesImportBtn');
        this.importInput = document.getElementById('notesPackageImportInput') as HTMLInputElement | null;
        this.markerCanvases = {
            xy: document.getElementById('noteMarkXY') as HTMLCanvasElement | null,
            xz: document.getElementById('noteMarkXZ') as HTMLCanvasElement | null,
            yz: document.getElementById('noteMarkYZ') as HTMLCanvasElement | null,
        };

        this.addBtn?.addEventListener('click', () => this.toggleAddPlacementMode());
        this.markersToggle?.addEventListener('change', () => {
            this.markersVisible = this.markersToggle?.checked ?? true;
            if (!this.markersVisible) {
                this.clearAllMarkers();
                return;
            }
            this.drawMarkers3D();
            this.host.scheduleSliceRender();
        });
        this.saveBtn?.addEventListener('click', () => this.saveNote());
        this.cancelBtn?.addEventListener('click', () => this.cancelEdit());
        this.exportBtn?.addEventListener('click', () => this.exportPackage());
        this.importBtn?.addEventListener('click', () => this.importInput?.click());
        this.importInput?.addEventListener('change', (e) => {
            const file = (e.target as HTMLInputElement).files?.[0];
            if (file) void this.importPackageFromFile(file);
            (e.target as HTMLInputElement).value = '';
        });
        this.prevBtn?.addEventListener('click', () => this.navigateNotes(-1));
        this.nextBtn?.addEventListener('click', () => this.navigateNotes(1));
        this.grip?.addEventListener('pointerdown', (e) => e.stopPropagation());
    }

    /** Whether the inline editor is currently open (blocks mode switching and shortcuts) */
    isEditorOpen(): boolean {
        return this.editorOpen;
    }

    isAddPlacementArmed(): boolean {
        return this.addPlacementArmed;
    }

    isPanelOpen(): boolean {
        return this.overlay?.classList.contains('open') ?? false;
    }

    /** Called when user clicks in Notes mode on a slice viewport. Returns true when click was consumed. */
    handleSliceClick(axis: ViewAxis, canvasX: number, canvasY: number): boolean {
        if (this.editorOpen || !this.addPlacementArmed) return false;

        const renderer = this.host.getSliceRenderer(axis);
        if (!renderer) return false;
        const volume = this.host.getVolume();
        if (!volume) return false;

        const [px, py] = renderer.canvasToSlice(canvasX, canvasY);
        const [nx, ny, nz] = volume.dimensions;
        const sliceIndex = this.host.getSliceIndex(axis);

        let vx: number;
        let vy: number;
        let vz: number;

        switch (axis) {
            case 'xy':
                vx = Math.max(0, Math.min(nx - 1, Math.round(px)));
                vy = Math.max(0, Math.min(ny - 1, Math.round(py)));
                vz = sliceIndex;
                break;
            case 'xz':
                vx = Math.max(0, Math.min(nx - 1, Math.round(px)));
                vy = sliceIndex;
                vz = Math.max(0, Math.min(nz - 1, Math.round(py)));
                break;
            case 'yz':
                vx = sliceIndex;
                vy = Math.max(0, Math.min(ny - 1, Math.round(px)));
                vz = Math.max(0, Math.min(nz - 1, Math.round(py)));
                break;
        }

        this.pendingAnchor = { type: 'voxel', voxel: [vx, vy, vz] };
        this.pendingViewState = this.host.captureViewSnapshot();
        this.editingNoteId = null;
        this.setAddPlacementArmed(false);
        this.openEditorForNew();
        return true;
    }

    openPanel(): void {
        if (!this.overlay) return;
        this.renderNoteList();
        this.overlay.classList.add('open');
        this.overlay.setAttribute('aria-hidden', 'false');
    }

    closePanel(): void {
        if (this.editorOpen) return;
        if (!this.overlay) return;
        this.setAddPlacementArmed(false);
        this.overlay.classList.remove('open');
        this.overlay.setAttribute('aria-hidden', 'true');
    }

    forceClosePanel(): void {
        if (!this.overlay) return;
        this.overlay.classList.remove('open');
        this.overlay.setAttribute('aria-hidden', 'true');
        this.setAddPlacementArmed(false);
        this.editorOpen = false;
        this.showListView();
    }

    /** Stop waiting for a click that places a note. Returns false if it wasn't. */
    cancelPlacement(): boolean {
        const armed = this.addPlacementArmed;
        this.setAddPlacementArmed(false);
        return armed;
    }

    private setAddPlacementArmed(armed: boolean): void {
        if (this.addPlacementArmed === armed) return;
        this.addPlacementArmed = armed;
        this.host.updateInteractionCursor();
        this.renderNoteList();
    }

    private openEditorForNew(): void {
        this.editorOpen = true;
        this.setAddPlacementArmed(false);
        if (this.editorTitle) this.editorTitle.textContent = 'New Note';
        if (this.titleInput) this.titleInput.value = '';
        if (this.bodyInput) this.bodyInput.value = '';
        this.showEditorView();
        this.openPanel();
        this.titleInput?.focus();
    }

    private toggleAddPlacementMode(): void {
        if (this.editorOpen) return;
        const volume = this.host.getVolume();
        if (!volume) return;
        this.editingNoteId = null;
        this.pendingAnchor = null;
        this.pendingViewState = null;
        this.setAddPlacementArmed(!this.addPlacementArmed);
        if (this.addPlacementArmed) this.host.onPlacementArmed();
    }

    private openEditorForEdit(note: InspectionNote): void {
        this.editorOpen = true;
        this.setAddPlacementArmed(false);
        this.editingNoteId = note.id;
        this.pendingAnchor = null;
        this.pendingViewState = null;
        if (this.editorTitle) this.editorTitle.textContent = 'Edit Note';
        if (this.titleInput) this.titleInput.value = note.title;
        if (this.bodyInput) this.bodyInput.value = note.body;
        this.showEditorView();
    }

    private saveNote(): void {
        const title = this.titleInput?.value.trim() ?? '';
        const body = this.bodyInput?.value.trim() ?? '';

        if (this.editingNoteId) {
            this.store.updateNote(this.editingNoteId, { title, body, viewState: this.host.captureViewSnapshot() });
        } else {
            if (!this.pendingAnchor || !this.pendingViewState) {
                this.cancelEdit();
                return;
            }
            const note: InspectionNote = {
                id: this.generateId(),
                title: title || `Note at [${this.pendingAnchor.voxel.join(', ')}]`,
                body,
                createdAt: new Date().toISOString(),
                anchor: this.pendingAnchor,
                viewState: this.pendingViewState,
                roiIds: [],
            };
            this.store.addNote(note);
        }

        this.pendingAnchor = null;
        this.pendingViewState = null;
        this.editingNoteId = null;
        this.editorOpen = false;
        this.setAddPlacementArmed(false);
        this.showListView();
        this.renderNoteList();
        this.host.scheduleSliceRender();
    }

    private cancelEdit(): void {
        this.pendingAnchor = null;
        this.pendingViewState = null;
        this.editingNoteId = null;
        this.editorOpen = false;
        this.setAddPlacementArmed(false);
        this.showListView();
    }

    private showListView(): void {
        if (this.listView) this.listView.style.display = '';
        if (this.editorView) this.editorView.style.display = 'none';
        if (this.closeBtn) this.closeBtn.disabled = false;
    }

    private showEditorView(): void {
        if (this.listView) this.listView.style.display = 'none';
        if (this.editorView) this.editorView.style.display = '';
        if (this.closeBtn) this.closeBtn.disabled = true; // Save or Cancel first
    }

    renderNoteList(): void {
        if (!this.notesList) return;
        const notes = this.store.getAll();
        const hasVolume = !!this.host.getVolume();

        if (this.notesCount) {
            const active = notes.findIndex((note) => note.id === this.store.activeNoteId);
            this.notesCount.textContent = active >= 0
                ? `${active + 1} of ${notes.length}`
                : `${notes.length} note${notes.length === 1 ? '' : 's'}`;
        }
        if (this.addBtn) {
            this.addBtn.disabled = !hasVolume;
            this.addBtn.classList.toggle('active', this.addPlacementArmed && hasVolume);
            this.addBtn.classList.toggle('notes-add-armed', this.addPlacementArmed && hasVolume);
            this.addBtn.textContent = this.addPlacementArmed && hasVolume ? 'Pick on Slice...' : '+ Add Note';
        }
        if (this.markersToggle) {
            this.markersToggle.checked = this.markersVisible;
            this.markersToggle.disabled = !hasVolume;
        }

        if (notes.length === 0) {
            this.notesList.innerHTML = this.addPlacementArmed
                ? '<div class="notes-empty">Click any slice viewport to place the note anchor.</div>'
                : '<div class="notes-empty">Click Add Note, then click a slice to place it.</div>';
        } else {
            this.notesList.innerHTML = '';
            for (const note of notes) {
                this.notesList.appendChild(this.createNoteListItem(note));
            }
        }

        this.updateNavButtons(notes);
        this.updateActiveDetail();
        this.drawMarkers3D();
        this.scrollActiveNoteIntoView();
    }

    private scrollActiveNoteIntoView(): void {
        if (!this.notesList || !this.store.activeNoteId) return;
        const activeRow = this.notesList.querySelector<HTMLElement>(`.note-row[data-note-id="${this.store.activeNoteId}"]`);
        if (!activeRow) return;
        requestAnimationFrame(() => {
            // Only the list: on phones the note's text above it has to stay in view.
            const list = this.notesList!;
            const row = activeRow.getBoundingClientRect();
            const view = list.getBoundingClientRect();
            const top = Math.min(0, row.top - view.top) + Math.max(0, row.bottom - view.bottom);
            list.scrollBy({ top, behavior: 'smooth' });
        });
    }

    private updateNavButtons(notes: InspectionNote[]): void {
        if (!this.prevBtn || !this.nextBtn) return;
        if (notes.length === 0) {
            this.prevBtn.disabled = true;
            this.nextBtn.disabled = true;
            return;
        }
        const activeId = this.store.activeNoteId;
        if (!activeId) {
            this.prevBtn.disabled = true;
            this.nextBtn.disabled = false;
            return;
        }
        const idx = notes.findIndex((note) => note.id === activeId);
        if (idx < 0) {
            this.prevBtn.disabled = true;
            this.nextBtn.disabled = false;
            return;
        }
        this.prevBtn.disabled = idx === 0;
        this.nextBtn.disabled = idx === notes.length - 1;
    }

    private startInitialNavigationCue(): void {
        if (!this.nextBtn) return;
        if (this.hasShownInitialNavigationCue) return;
        const notes = this.store.getAll();
        if (notes.length === 0 || this.nextBtn.disabled) return;

        this.stopInitialNavigationCue();
        this.hasShownInitialNavigationCue = true;
        this.nextBtn.closest('.notes-nav-actions')?.classList.add('notes-nav-actions-emphasis');
        this.nextBtn.classList.add('notes-nav-btn-emphasis');
        this.navCueTimer = window.setTimeout(() => {
            this.stopInitialNavigationCue();
        }, 6750);
    }

    private stopInitialNavigationCue(): void {
        if (this.navCueTimer !== null) {
            window.clearTimeout(this.navCueTimer);
            this.navCueTimer = null;
        }
        this.nextBtn?.closest('.notes-nav-actions')?.classList.remove('notes-nav-actions-emphasis');
        this.nextBtn?.classList.remove('notes-nav-btn-emphasis');
    }

    beginInitialGuidedReview(delayMs = 1000): void {
        const notes = this.store.getAll();
        if (notes.length === 0 || this.store.activeNoteId || this.hasShownInitialNavigationCue) return;
        if (this.initialReviewRevealTimer !== null) {
            window.clearTimeout(this.initialReviewRevealTimer);
        }
        this.initialReviewRevealTimer = window.setTimeout(() => {
            this.initialReviewRevealTimer = null;
            if (this.store.getAll().length === 0 || this.store.activeNoteId || this.hasShownInitialNavigationCue) return;
            this.openPanel();
            this.startInitialNavigationCue();
        }, delayMs);
    }

    private navigateNotes(direction: -1 | 1): void {
        this.stopInitialNavigationCue();
        const notes = this.store.getAll();
        if (notes.length === 0) return;
        const activeId = this.store.activeNoteId;
        if (!activeId) {
            if (direction > 0) {
                this.goToNote(notes[0].id);
            }
            return;
        }
        const idx = notes.findIndex((note) => note.id === activeId);
        if (idx < 0) {
            if (direction > 0) {
                this.goToNote(notes[0].id);
            }
            return;
        }
        const nextIdx = idx + direction;
        if (nextIdx < 0 || nextIdx >= notes.length) return;
        this.goToNote(notes[nextIdx].id);
    }

    private updateActiveDetail(): void {
        if (!this.noteActiveName || !this.noteActiveBody || !this.noteActiveEmpty) return;
        const note = this.store.activeNoteId ? this.store.findById(this.store.activeNoteId) : null;
        if (note) {
            this.noteActiveName.textContent = note.title || '(untitled)';
            this.noteActiveBody.textContent = note.body;
            this.noteActiveName.style.display = '';
            this.noteActiveBody.style.display = note.body ? '' : 'none';
            this.noteActiveEmpty.style.display = 'none';
        } else {
            this.noteActiveName.style.display = 'none';
            this.noteActiveBody.style.display = 'none';
            this.noteActiveEmpty.style.display = '';
        }
    }

    private createNoteListItem(note: InspectionNote): HTMLElement {
        const row = document.createElement('div');
        row.className = 'note-row';
        row.dataset.noteId = note.id;
        if (this.store.activeNoteId === note.id) row.classList.add('active');

        const date = new Date(note.createdAt).toLocaleDateString();

        const nameWrap = document.createElement('div');
        nameWrap.className = 'note-row-name-wrap';

        const titleSpan = document.createElement('span');
        titleSpan.className = 'note-row-title';
        titleSpan.textContent = note.title || '(untitled)';
        titleSpan.title = note.title || '(untitled)';

        const dateSpan = document.createElement('span');
        dateSpan.className = 'note-row-date';
        dateSpan.textContent = date;

        nameWrap.append(titleSpan, dateSpan);

        const actionCell = document.createElement('div');
        actionCell.className = 'seg-roi-action-cell';

        const gotoBtn = document.createElement('button');
        gotoBtn.type = 'button';
        gotoBtn.className = 'seg-roi-visibility';
        gotoBtn.title = 'Go to note';
        gotoBtn.setAttribute('aria-label', 'Go to note');
        gotoBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 21s-6-4.35-6-10a6 6 0 1 1 12 0c0 5.65-6 10-6 10z"></path><circle cx="12" cy="11" r="2.2"></circle></svg>';
        gotoBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.goToNote(note.id);
            setActionsOpen(false);
        });

        const actionStrip = document.createElement('div');
        actionStrip.className = 'seg-roi-inline-actions';
        actionStrip.hidden = true;
        actionStrip.addEventListener('click', (e) => e.stopPropagation());

        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'seg-roi-inline-btn';
        editBtn.title = 'Edit note';
        editBtn.setAttribute('aria-label', 'Edit note');
        editBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4z"></path></svg>';
        editBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const n = this.store.findById(note.id);
            if (n) this.openEditorForEdit(n);
            setActionsOpen(false);
        });

        const deleteBtn = document.createElement('button');
        deleteBtn.type = 'button';
        deleteBtn.className = 'seg-roi-inline-btn danger';
        deleteBtn.title = 'Delete note';
        deleteBtn.setAttribute('aria-label', 'Delete note');
        deleteBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16"></path><path d="M9 3h6"></path><path d="M8 7v12"></path><path d="M16 7v12"></path><path d="M6 7l1 14h10l1-14"></path></svg>';
        deleteBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.deleteNote(note.id);
        });

        actionStrip.append(editBtn, deleteBtn);
        actionCell.append(gotoBtn, actionStrip);

        const menuToggle = document.createElement('button');
        menuToggle.type = 'button';
        menuToggle.className = 'seg-roi-menu-toggle';
        menuToggle.textContent = '...';
        menuToggle.title = 'Note actions';
        menuToggle.setAttribute('aria-label', 'Note actions');
        menuToggle.setAttribute('aria-expanded', 'false');

        const setActionsOpen = (open: boolean): void => {
            actionStrip.hidden = !open;
            gotoBtn.hidden = open;
            menuToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        };

        menuToggle.addEventListener('click', (e) => {
            e.stopPropagation();
            setActionsOpen(actionStrip.hidden);
        });

        row.addEventListener('click', () => {
            this.stopInitialNavigationCue();
            this.store.setActiveNote(note.id);
            this.renderNoteList();
            this.host.scheduleSliceRender();
        });
        row.append(nameWrap, actionCell, menuToggle);
        return row;
    }

    private goToNote(id: string): void {
        const note = this.store.findById(id);
        if (!note) return;
        this.stopInitialNavigationCue();
        this.setAddPlacementArmed(false);
        this.store.setActiveNote(id);
        this.host.applyViewSnapshot(note.viewState, { animate: true, durationMs: 352, restoreLayout: false });
        this.renderNoteList();
    }

    private deleteNote(id: string): void {
        this.store.removeNote(id);
        this.renderNoteList();
        this.host.scheduleSliceRender();
    }

    /** Draw the note markers over the 3D view; they show through the volume. */
    drawMarkers3D(): void {
        const canvas = this.markerCanvas3D;
        const volume = this.host.getVolume();
        const notes = this.markersVisible && volume ? this.store.getAll() : [];
        if (!canvas || (notes.length === 0 && !this.markers3DDrawn)) return;

        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(canvas.clientWidth * dpr);
        canvas.height = Math.round(canvas.clientHeight * dpr);
        const ctx = canvas.getContext('2d');
        this.markers3DDrawn = notes.length > 0;
        if (!ctx || !volume) return;
        const side = Math.min(canvas.width, canvas.height);
        for (const note of notes) {
            const point = note.anchor.voxel.map((v, i) => (v + 0.5) / volume.dimensions[i]) as [number, number, number];
            const offset = this.host.projectTo3DView(point);
            if (offset) this.drawMarker(ctx, note, canvas.width / 2 + offset[0] * side, canvas.height / 2 + offset[1] * side, dpr);
        }
    }

    private drawMarker(ctx: CanvasRenderingContext2D, note: InspectionNote, cx: number, cy: number, dpr: number): void {
        const isActive = this.store.activeNoteId === note.id;
        const r = (isActive ? 8 : 6) * dpr;
        ctx.strokeStyle = isActive ? '#ff8c00' : '#00d4ff';
        ctx.fillStyle = isActive ? 'rgba(255,140,0,0.25)' : 'rgba(0,212,255,0.18)';
        ctx.lineWidth = (isActive ? 2.5 : 2) * dpr;
        ctx.beginPath();
        ctx.moveTo(cx, cy - r);
        ctx.lineTo(cx + r, cy);
        ctx.lineTo(cx, cy + r);
        ctx.lineTo(cx - r, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
    }

    /** Draw note markers on the 2D canvas overlay for a specific axis/slice */
    drawMarkersForAxis(axis: ViewAxis, sliceIndex: number): void {
        const canvas = this.markerCanvases[axis];
        const gpuCanvas = this.host.getSliceCanvas(axis);
        const renderer = this.host.getSliceRenderer(axis);
        if (!canvas || !gpuCanvas || !renderer) return;

        // No markers to draw and none to erase: leave the overlay alone. Creating
        // its 2D context costs tens of ms per canvas, and this runs on the way to
        // the first image of every volume.
        const notes = this.store.getAll();
        const wanted = this.markersVisible && notes.length > 0;
        if (!wanted && !this.markersDrawn[axis]) return;

        if (canvas.width !== gpuCanvas.width || canvas.height !== gpuCanvas.height) {
            canvas.width = gpuCanvas.width;
            canvas.height = gpuCanvas.height;
        }

        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        this.markersDrawn[axis] = wanted;
        if (!wanted) return;

        const dpr = gpuCanvas.width / (gpuCanvas.clientWidth || 1);

        for (const note of notes) {
            const [vx, vy, vz] = note.anchor.voxel;
            let sliceX: number;
            let sliceY: number;
            let matchesSlice: boolean;

            switch (axis) {
                case 'xy':
                    matchesSlice = vz === sliceIndex;
                    sliceX = vx;
                    sliceY = vy;
                    break;
                case 'xz':
                    matchesSlice = vy === sliceIndex;
                    sliceX = vx;
                    sliceY = vz;
                    break;
                case 'yz':
                    matchesSlice = vx === sliceIndex;
                    sliceX = vy;
                    sliceY = vz;
                    break;
            }

            if (!matchesSlice) continue;

            const [cx, cy] = renderer.sliceToCanvas(sliceX + 0.5, sliceY + 0.5);
            this.drawMarker(ctx, note, cx, cy, dpr);
        }
    }

    // ========== Export / Import ==========

    private exportPackage(): void {
        const volume = this.host.getVolume();
        if (!volume) {
            window.alert('No volume loaded.');
            return;
        }

        const payload: InspectionPackagePayload = {
            format: 'viewer-inspection-package-v1',
            packageVersion: 1,
            createdAt: new Date().toISOString(),
            volumeInfo: {
                dimensions: [...volume.dimensions] as [number, number, number],
                spacing: [...volume.spacing] as [number, number, number],
                dataType: volume.dataType,
            },
            notes: this.store.getAll(),
        };

        const segPayload = this.host.buildSegmentationPayload();
        if (segPayload) {
            payload.segmentation = segPayload as SegmentationPackageRef;
        }

        const stem = this.sanitizeFileStem(this.host.getDisplayFileName() || 'inspection', 'inspection');
        this.downloadJson(payload, `${stem}_inspection`);
    }

    private async importPackageFromFile(file: File): Promise<void> {
        const volume = this.host.getVolume();
        if (!volume) {
            window.alert('Load a volume before importing inspection packages.');
            return;
        }

        let parsed: unknown;
        try {
            parsed = JSON.parse(await file.text());
        } catch {
            window.alert('Selected file is not valid JSON.');
            return;
        }

        if (!this.isInspectionPackage(parsed)) {
            window.alert('Unsupported inspection package format (expected viewer-inspection-package-v1).');
            return;
        }

        const pkg = parsed;
        const [vx, vy, vz] = volume.dimensions;
        const [px, py, pz] = pkg.volumeInfo.dimensions;
        if (vx !== px || vy !== py || vz !== pz) {
            const proceed = window.confirm(
                `Package dimensions (${px}×${py}×${pz}) do not match current volume (${vx}×${vy}×${vz}). Continue anyway?`,
            );
            if (!proceed) return;
        }

        // Import segmentation FIRST (rebuilds ROI registry)
        if (pkg.segmentation) {
            try {
                await this.host.importSegmentationFromPayload(pkg.segmentation);
            } catch (err) {
                console.warn('Failed to import segmentation from inspection package:', err);
            }
        }

        // Then import notes
        const notes = this.validateNotes(pkg.notes);
        this.store.replaceAll(notes);
        this.renderNoteList();
        this.openPanel();
        this.host.scheduleSliceRender();
    }

    private validateNotes(raw: unknown): InspectionNote[] {
        const results: InspectionNote[] = [];
        if (!Array.isArray(raw)) return results;
        for (const n of raw) {
            if (!n || typeof n !== 'object') continue;
            const note = n as Record<string, unknown>;
            if (typeof note['id'] !== 'string') continue;
            if (typeof note['title'] !== 'string') continue;
            if (!note['anchor'] || typeof note['anchor'] !== 'object') continue;
            const anchor = note['anchor'] as Record<string, unknown>;
            if (!Array.isArray(anchor['voxel']) || anchor['voxel'].length !== 3) continue;
            if (!note['viewState']) continue;
            results.push(n as InspectionNote);
        }
        return results;
    }

    private isInspectionPackage(v: unknown): v is InspectionPackagePayload {
        if (!v || typeof v !== 'object') return false;
        const obj = v as Record<string, unknown>;
        const volumeInfo = obj['volumeInfo'] as Record<string, unknown> | null | undefined;
        const dims = volumeInfo && typeof volumeInfo === 'object' ? volumeInfo['dimensions'] : undefined;
        return (
            obj['format'] === 'viewer-inspection-package-v1'
            && Array.isArray(obj['notes'])
            // Import compares these against the loaded volume before anything else.
            && Array.isArray(dims) && dims.length === 3 && dims.every(d => typeof d === 'number')
        );
    }

    private generateId(): string {
        return `note-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
    }

    private sanitizeFileStem(name: string, fallback: string): string {
        const normalized = name
            .replace(/\.[^.]+$/, '')
            .replace(/[^a-zA-Z0-9_\-]/g, '_')
            .replace(/_{2,}/g, '_')
            .slice(0, 60);
        return normalized || fallback;
    }

    private downloadJson(payload: unknown, stem: string): void {
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = `${stem}.json`;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
    }

    /** Get all notes as a plain array (used by PackageExporter). */
    getAllNotes(): InspectionNote[] {
        return this.store.getAll();
    }

    /**
     * Directly import notes from a manifest array (no file parsing, no dimension check).
     * Called by ViewerApp when loading a ?manifest= package.
     */
    importNotesFromManifest(notes: InspectionNote[]): void {
        const validated = this.validateNotes(notes);
        this.store.replaceAll(validated);
        this.renderNoteList();
        this.host.scheduleSliceRender();
    }

    /** Load notes to be read in order, and show the first one. */
    startTour(notes: InspectionNote[]): void {
        this.importNotesFromManifest(notes);
        this.openPanel();
        this.navigateNotes(1);
        this.startInitialNavigationCue();
    }

    /** Called when loading a new volume — clears all notes state */
    resetRuntimeState(): void {
        if (this.initialReviewRevealTimer !== null) {
            window.clearTimeout(this.initialReviewRevealTimer);
            this.initialReviewRevealTimer = null;
        }
        this.stopInitialNavigationCue();
        this.store.clearNotes();
        this.pendingAnchor = null;
        this.pendingViewState = null;
        this.editingNoteId = null;
        this.editorOpen = false;
        this.addPlacementArmed = false;
        this.markersVisible = true;
        this.hasShownInitialNavigationCue = false;
        if (this.markersToggle) {
            this.markersToggle.checked = true;
        }
        this.showListView();
        this.renderNoteList();
        this.forceClosePanel();
        this.clearAllMarkers();
    }

    private clearAllMarkers(): void {
        const canvas3D = this.markerCanvas3D;
        if (canvas3D && this.markers3DDrawn) canvas3D.getContext('2d')?.clearRect(0, 0, canvas3D.width, canvas3D.height);
        this.markers3DDrawn = false;
        for (const axis of AXES) {
            const canvas = this.markerCanvases[axis];
            if (canvas && this.markersDrawn[axis]) {
                const ctx = canvas.getContext('2d');
                ctx?.clearRect(0, 0, canvas.width, canvas.height);
            }
            this.markersDrawn[axis] = false;
        }
    }

    dispose(): void {
        if (this.initialReviewRevealTimer !== null) {
            window.clearTimeout(this.initialReviewRevealTimer);
            this.initialReviewRevealTimer = null;
        }
        this.stopInitialNavigationCue();
        this.clearAllMarkers();
    }
}
