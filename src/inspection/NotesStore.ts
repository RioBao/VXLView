import type { InspectionNote } from './InspectionTypes.js';

/** Simple CRUD store for inspection notes (no EventEmitter — callers handle UI updates) */
export class NotesStore {
    private _notes: InspectionNote[] = [];
    private _activeNoteId: string | null = null;

    get notes(): readonly InspectionNote[] {
        return this._notes;
    }

    get activeNoteId(): string | null {
        return this._activeNoteId;
    }

    addNote(note: InspectionNote): void {
        this._notes.push(note);
    }

    updateNote(id: string, patch: Partial<Pick<InspectionNote, 'title' | 'body' | 'roiIds' | 'viewState'>>): void {
        const note = this._notes.find(n => n.id === id);
        if (!note) return;
        if (patch.title !== undefined) note.title = patch.title;
        if (patch.body !== undefined) note.body = patch.body;
        if (patch.roiIds !== undefined) note.roiIds = patch.roiIds;
        if (patch.viewState !== undefined) note.viewState = patch.viewState;
    }

    removeNote(id: string): void {
        const idx = this._notes.findIndex(n => n.id === id);
        if (idx >= 0) this._notes.splice(idx, 1);
        if (this._activeNoteId === id) this._activeNoteId = null;
    }

    clearNotes(): void {
        this._notes = [];
        this._activeNoteId = null;
    }

    setActiveNote(id: string): void {
        this._activeNoteId = id;
    }

    clearActiveNote(): void {
        this._activeNoteId = null;
    }

    findById(id: string): InspectionNote | null {
        return this._notes.find(n => n.id === id) ?? null;
    }

    getAll(): InspectionNote[] {
        return [...this._notes];
    }

    /** Replace all notes (used by import) */
    replaceAll(notes: InspectionNote[]): void {
        this._notes = notes.map(n => ({ ...n }));
        this._activeNoteId = null;
    }
}
