# VXL View

**Open. Inspect. Decide.** An instant industrial CT viewer that runs in the browser, with nothing to install.

### [▶ Open the viewer at vxlview.com](https://vxlview.com)

Then click a sample scan, or drop your own on the page: RAW, DICOM, NIfTI, TIFF or `.vxl`. It runs locally: your files are not uploaded.

![One CT scan of a desert iguana at two iso values: the scaly head, and the skull inside it](docs/skin-and-skull.png)

*One scan, two iso values. The sample opens with a short tour that takes you from the skin to the inside of the bone:*

![The tour of the sample scan: three slice views, the skull in 3D and the notes panel](docs/screenshot.png)

<sub>Sample scan: desert iguana (*Dipsosaurus dorsalis*), Dr. Jessie Maisano, [University of Texas High-Resolution X-ray CT Facility](http://digimorph.org/specimens/Dipsosaurus_dorsalis/), archive 0787, via [NiiVue](https://github.com/neurolabusc/niivue-images). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).</sub>

A browser viewer for industrial CT volumes, built with WebGPU and vanilla TypeScript. It shows three orthogonal slice views and a 3D view, opens files larger than memory, and streams remote volumes one slice at a time.

- **Local files stay local.** They are read in the browser; nothing is uploaded.
- **Fast first image.** The centre slice is drawn before the rest of the file is read.
- **Runs on most graphics hardware.** WebGPU where the browser has it, WebGL 2 where it doesn't.
- **Made for inspection.** Check what a scan contains, look for porosity, measure, and share a visual reference without starting a full analysis suite.
- **Segmentation, notes and packages.** Paint regions, pin notes to voxels, and export it all as one `.zip`.

> **Not a medical device.** The viewer opens DICOM and NIfTI files, but it is not certified or intended for diagnosis or any other clinical use.

## Run It Yourself

Needs Node 22+ and a current browser. The viewer uses WebGPU, and falls back to WebGL 2 where WebGPU is missing.

```bash
npm install
npm run sample  # Optional: write a small synthetic scan to testdata/sample/
npm run dev     # Vite dev server with HMR
npm run build   # TypeScript check + production build
```

Open `sample.raw` and `sample.json` together to try it out. If you host the viewer yourself, replace `public/PRIVACY.txt` with your own notice and the vxlview.com address in the `og:` lines of `index.html`. To host the build in a subfolder, set `VITE_APP_BASE=/subfolder/` when building.

## Supported Formats

| Format | Extensions | Notes |
|--------|-----------|-------|
| RAW + metadata | `.raw` + `.json` / `.volumeinfo` / `.dat` | Requires paired metadata file with dimensions, data type, spacing |
| DICOM | `.dcm` | Single files, series, multi-frame; auto-sorts by InstanceNumber/SliceLocation |
| NIfTI | `.nii`, `.nii.gz` | NIfTI-1 format, gzip supported |
| VXL | `.vxl` | Opened from disk, or streamed from a URL with `?vxl=` |
| Inspection package | `.zip` | Packages made with Export; open in view-only package mode |
| TIFF | `.tif`, `.tiff` | Single and multi-page stacks (8/16-bit grayscale) |
| 2D Images | `.png`, `.jpg`, `.bmp`, etc. | Loaded as single-slice volumes via canvas |

Files that don't state a voxel size (most TIFFs and images) are measured in voxels. Click the dataset info in the footer to enter a size in mm.

## Architecture

| Folder | Contents |
|--------|----------|
| `src/app/` | UI: `ViewerApp` orchestrates, feature classes add segmentation, notes and packages |
| `src/gpu/` | Slice and 3D renderers for WebGPU and WebGL 2, and their shaders |
| `src/data/` | Volume containers: in memory, streamed from a local file, streamed over HTTP |
| `src/loaders/` | One loader per file format |
| `src/formats/` | The VXL container format and its writer |
| `src/segmentation/` | Masks, regions and editing operations |
| `src/inspection/`, `src/package/` | Notes, package export/import, sharing |
| `tools/` | VXL packer, sample generator, benchmarks |

## Features

### 2D Slice Viewing
- Three orthogonal views: XY (Axial), XZ (Coronal), YZ (Sagittal)
- Aspect-correct fitting with zoom and pan
- Scroll through slices with mouse wheel
- Window/level adjustment via histogram handles
- Crosshair overlay with volume coordinate display

### 3D Rendering
- Four views: shaded isosurface, sum projection, MIP and MinIP. The sum projection leaves out the background and fades values below the material threshold, so it shows thickness but is not quantitative
- One slider per view: iso value for the isosurface, which starts at the material edges found in the scan, and brightness for the others
- Stays fluid while you turn it: moving frames are drawn as sharp as the GPU allows, and the full picture follows when you stop
- Clipping plane that cuts the volume open at one of the slices and moves with it
- Orthographic projection with a trackball camera (drag to rotate, Dragonfly-style controls)
- Adjustable resolution scaling (0.25x, 0.5x, 1x)

### Measuring, Segmentation and Notes
- Ruler in mm, or in voxels when the file has no voxel size
- Regions painted with a brush, or selected by threshold or region growing, with voxel count, volume, mean and standard deviation
- Notes pinned to a voxel, marked in the slices and in 3D, each with the view it was written in. **Previous** and **Next** step through them like a tour.

### Interaction
| Action | Binding |
|--------|---------|
| Pan (2D) | Left-click drag |
| Zoom (2D) | Ctrl + mouse wheel, hold mouse wheel and drag (down = in, up = out), or `+` / `-` keys |
| Scroll slices | Mouse wheel on 2D viewport |
| Navigate slices | Arrow keys (Left/Right = +/-1, Up/Down = +/-10) |
| Jump to first/last | Home / End |
| Rotate (3D) | Left-click drag on 3D viewport (trackball: the volume follows the mouse) |
| Rotate around one axis (3D) | Hold `D` (horizontal only) or `Q` (vertical only) while dragging |
| Spin in the view plane (3D) | Hold `E` while dragging around the centre |
| Pan (3D) | Left + right drag, or Shift + left drag |
| Zoom (3D) | Mouse wheel, or hold mouse wheel and drag (down = in, up = out), on 3D viewport |
| Toggle crosshairs | `C` key, or in the View menu |
| Set crosshair | Click on 2D viewport (when crosshairs enabled) |
| Ruler | `M` key or Ruler button, then drag on a 2D viewport |
| Segmentation / Notes | `S` / `N` key |
| Window/level | `H` key or Contrast button, then drag the histogram min/max handles |
| Contrast from a region | Open Contrast (`H`), or press `W`, then drag a box on a slice |
| Maximize viewport | Double-click any viewport |
| Restore viewports | Double-click again or Escape |
| Close a panel or tool | Its ✕, its button, or Escape (the latest one first) |
| Open files | `O` key or Open button |
| Rotate all views | `T` key, or in the View menu |
| Reset view | `R` key, or in the View menu |
| Fullscreen | `F` key or Fullscreen button |

On a touch screen:

| Action | Control |
|--------|---------|
| Navigate slices | Swipe up or down on a slice |
| Use the ruler, contrast box, crosshairs or brush | Turn it on, then drag with one finger |
| Rotate (3D) | Drag with one finger |
| Zoom and pan | Pinch and drag with two fingers |
| Maximize or restore a view | Double-tap |

On phones, the segmentation tools are hidden; regions in an opened package are still shown.

### Technical Details
- **Minimal runtime dependencies** — utif2 (TIFF), fflate (ZIP packaging)
- **WebGPU rendering** — slices and 3D in WGSL shaders, with a simpler WebGL 2 fallback that is only downloaded when needed
- **Storage buffers** for slice data (not textures) — supports any numeric data type
- **Adapter-aware buffer limits** — requests maximum GPU buffer size for large volumes
- **DPR-aware** — 2D canvases render at device pixel ratio for sharp display
- **Dark theme** with CSS custom properties
- **Large files** — RAW files up to 2 GB fill memory progressively while you look at them; larger ones are streamed from disk, optionally through a browser-side copy that makes the side views fast

## Packages and Sharing

**Export** writes a `.zip` with the volume, regions, notes and current view. Anyone can open it in the viewer.

**Host it yourself:** put a `.vxl` on any static host with Range and CORS support and link to `?vxl=<url>`, or host an unpacked package and link to `?manifest=<url of package.json>`.

## VXL Streaming Format

VXL is a custom binary container for streaming large CT volumes over HTTP Range requests from static storage (see `src/formats/vxl.ts`).

A file holds a pyramid of resolution levels. Each level stores its voxels three times, once per viewing axis, as plain slices in order ("slice stacks"). Any slice on any axis, at any level, is one contiguous byte range, so the viewer fetches exactly the slice on screen with a single request. Voxels are stored uncompressed in their native type (lossless codecs save under 10% on CT data).

The price is storage: a streamable file is about 3.4x the RAW size. Files that are only read whole (ROI masks, the volume inside a downloadable ZIP package) store just the xy stack.

### CLI Packer

```bash
# Pack a RAW volume for streaming (xy, xz and yz stacks at every level)
npx tsx tools/vxl-pack.ts input.raw meta.json output.vxl

# xy stack only (about 1.14x the RAW size; XZ/YZ views stay low-res when streamed)
npx tsx tools/vxl-pack.ts --xy-only input.raw meta.json output.vxl

# More memory for building the xz/yz stacks means fewer passes over the RAW file
npx tsx tools/vxl-pack.ts --memory-mb=1024 input.raw meta.json output.vxl
```

Metadata file can be `.json`, `.volumeinfo`, or `.dat`. The RAW file is read in passes and never held whole. `npm test` checks the writer against the format definition, and the loaders.

### Loading Sequence

1. One Range request for the first 1.5 MB: header, level table and the smallest level (a complete low-res volume). The first image is drawn from this.
2. Each view requests its full-resolution slice (one request each, of exactly the slice's bytes). Slices over 4 MB are preceded by a coarser one.
3. In the background the low-res volume (3D view and scroll fallback) is upgraded to the largest level under 3 MB, then to the largest under 40 MB.

Scrolling fetches one slice per position; once the user works in a view, its neighbours are prefetched.

### Serving

```bash
# Local testing (requires CORS + Range support)
npm run dev
# Files in testdata/ are served with Range support: http://localhost:5173/?vxl=/myvolume.vxl
```

For production, host the `.vxl` file on S3, Azure Blob, or any CDN that supports HTTP Range requests and CORS. If you never overwrite a published file, use long-lived `Cache-Control` headers.

## Conventions

- Vanilla TypeScript, no UI framework
- Strict mode (`noUnusedLocals`, `noUnusedParameters`)
- ES2022 target
- WGSL shaders imported as raw strings via Vite
- EventEmitter pattern for state management

## Contributing

What changed in each version is in [CHANGELOG.md](CHANGELOG.md). See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems as described in [SECURITY.md](SECURITY.md).

## License

VXL View is licensed under [Apache-2.0](LICENSE). The "VXL View" name and logos are not covered: you may keep them in unmodified copies, but please use your own in a modified version you distribute.

The sample scan and the pictures of it in `docs/` are not under Apache-2.0 but [CC BY-NC 4.0](public/samples/LICENSE.txt), which does not allow commercial use. If you use the viewer commercially, leave the iguana files in `public/samples/` and the sample button out of your copy.

The battery scan is streamed from the address in `VITE_BATTERY_SCAN_URL` when the viewer is built; without it, its button is hidden. It is [CC BY 4.0](public/samples/LICENSE.txt).

Third-party notices are in [public/THIRD-PARTY-NOTICES.txt](public/THIRD-PARTY-NOTICES.txt).
