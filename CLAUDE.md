# VXL View

Industrial CT Viewer, WebGPU with a WebGL 2 fallback. Apache-2.0. The share server behind the optional Share button lives in a separate private repo.

## Quick Start

```bash
npm install
npm run dev     # Vite dev server with HMR
npm run build   # TypeScript check + production build
npm run bench -- <raw> <metadata>   # Load-time benchmark in headless Chrome (see tools/bench/load-bench.mjs)
```

## Architecture

```
src/
  main.ts                           # Entry point: imports CSS, boots ViewerApp
  types.ts                          # Shared types: ViewAxis, VolumeMetadata, etc.
  styles/main.css                   # Dark theme CSS with custom properties
  gpu/
    graphics.ts                      # createGraphics(): WebGPU, or WebGL 2 as fallback
    SliceRenderer.ts                 # 2D slice renderer base: view state, canvas/slice geometry
    MIPRenderer.ts                   # 3D renderer base: camera, display state, upload preparation
    WebGPUContext.ts                 # WebGPU device singleton, canvas configuration
    WebGPUSliceRenderer.ts           # Slices with WebGPU (storage buffers), shaders/slice.wgsl
    WebGPUMIPRenderer.ts             # 3D with WebGPU, all modes, shaders/mip.wgsl
    WebGLView.ts                     # Shared WebGL plumbing: context, program, textures
    WebGLSliceRenderer.ts            # Slices with WebGL, shaders/slice.frag (keep in step with slice.wgsl)
    WebGLMIPRenderer.ts              # 3D with WebGL, kept simple: no compositing or lighting, shaders/mip.frag
  data/
    VolumeData.ts                    # 3D volume container, slice extraction, min/max
    StreamingVolumeData.ts           # Bricked streaming volume (local HTTP Range)
    NetworkVolumeData.ts             # Remote HTTP Range streaming: one request per slice, LRU slice cache
    voxelSize.ts                     # Voxel size in mm, or marked unknown when the file has none
    VolumeStore.ts                   # ViewerVolume union type
  formats/
    vxl.ts                           # VXL container format: slice stacks per axis + level pyramid (shared browser + CLI)
    vxlWriter.ts                     # Streaming VXL writer (browser pack worker + CLI)
  loaders/
    VolumeLoader.ts                  # Dispatch FileGroup → appropriate loader
    rawMetadata.ts                   # .json/.volumeinfo/.dat parsers for RAW volumes
    RawLoader.ts                     # RAW + JSON/volumeinfo/DAT metadata
    DicomLoader.ts                   # DICOM binary parser, series/multi-frame
    NiftiLoader.ts                   # NIfTI-1 (.nii, .nii.gz)
    TiffLoader.ts                    # Single + multi-page TIFF via utif2
    ImageLoader.ts                   # 2D images (PNG, JPG, etc.) via canvas
    VxlLoader.ts                     # loadVxlFromUrl(), ?vxl= query param
  segmentation/
    ROIModel.ts                      # ROI data model and registry
  inspection/
    NotesStore.ts                    # In-memory notes store (getAll, add, remove, active)
    InspectionTypes.ts               # InspectionNote, NoteAnchor, ViewSnapshot, package types
  app/
    UIState.ts                       # Typed EventEmitter + ViewerState
    FilePicker.ts                    # Drag-and-drop & button file selection, file grouping
    ViewerApp.ts                     # App orchestrator: init, controls, resize
    SegmentationFeature.ts           # Segmentation tools, ROI panel, stats
    SliceInteractionController.ts    # Slice mouse/touch routing (pan, zoom, click modes)
    NotesFeature.ts                  # Notes mode: placement, panel, markers, export/import
tools/
  vxl-pack.ts                        # CLI packer: RAW + metadata → .vxl (slice stacks + pyramid)
  vxl-selftest.ts                    # Writer/format self-test (npm run test:vxl)
  loader-selftest.ts                 # Voxel size and grey values per file format (npm run test:loaders)
  bench/                             # Load-time benchmark + view regression checks, incl. WebGPU vs WebGL (headless Chrome, real GPU)
```

## Conventions

- **Vanilla TypeScript** — no UI framework, no runtime deps
- **Strict mode** — `noUnusedLocals`, `noUnusedParameters`
- **ES2022 target** — top-level await, private fields OK
- **CSS custom properties** for theming (`--bg`, `--panel`, `--sep`, `--accent`, etc.)
- **EventEmitter pattern** for state changes (UIState.on/emit)
- **Feature classes** (SegmentationFeature, NotesFeature) accept a `host` interface — keeps ViewerApp as the orchestrator without coupling features to it directly
- Shader files use `.wgsl` extension (imported as assets via Vite)

## Phase Roadmap

- **Phase 0** (done): Scaffold — build tooling, UI shell, WebGPU init, file picker
- **Phase 1** (done): Volume loading — RAW, DICOM, NIfTI, TIFF, 2D image parsers
- **Phase 2** (done): 2D slice rendering — WebGPU shader pipeline, scroll navigation
- **Phase 3** (done): 3D MIP rendering — ray marching in fragment shader
- **Phase 4** (done): Interaction — zoom, pan, window/level, crosshairs, histogram, keyboard shortcuts, double-click maximize
- **Phase 5** (done): Polish — progressive loading, ROI selection, histogram DPI, error states
- **Phase 6** (done): VXL streaming — HTTP Range container, remote streaming, CLI packer
- **Phase 7** (done): Notes & Inspection — location-anchored notes, placement mode, detail panel, marker overlay, JSON package export/import
- **Phase 8** (superseded): LZ4 brick compression — removed with VXL version 2
- **VXL v2** (done): slice stacks per axis — any slice is one Range request; uncompressed; ~3.4× RAW size when packed for streaming

## Notes Feature (Phase 7)

Notes are location-anchored annotations tied to a specific voxel coordinate and view snapshot.

**Workflow:**
1. Press `N` or click the notes dock button to enter Notes mode
2. Click `+ Add Note` (arms placement mode — button pulses, cursor changes)
3. Click any slice viewport to place the note anchor at that voxel
4. Fill in title/body in the inline editor, then Save
5. Click a note row to select it and see its content in the detail panel
6. Click the arrow (→) button on a row to navigate back to that note's view snapshot
7. `...` menu on each row exposes Edit and Delete

**Panel structure** (mirrors Segmentation panel):
- Section 1: Note list + `+ Add Note` button
- Section 2: Active note detail (title + body, like ROI stats)
- Section 3: Display Controls (show/hide markers toggle)
- Section 4: Export / Import (collapsible, exports full inspection package as JSON)

**Marker overlay:** Diamond shapes drawn on a 2D canvas overlay per viewport; cyan = default, orange = active note. Only rendered on the slice where the note's voxel lies.
