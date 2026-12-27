# Changelog

## Unreleased

- New 3D view **Isosurface**, shaded. The iso value starts at the material edges found in the scan; one slider changes it.
- One menu chooses the 3D view: Isosurface, Sum projection, MIP or MinIP. Quality, Mode, Gamma, Transfer Function and Lighting are gone. The Compositing mode, which could hang the GPU, is replaced by Isosurface; saved views that used it open as Isosurface.
- The 3D view stays fluid on slow computers: it draws fewer pixels while moving and sharpens when it rests
- Sum projection replaces Average: it adds up the grey values above background along each ray, so thickness counts, and sets its own exposure. Values below the material threshold are faded down to suppress noise, so it is not quantitative.
- A second sample, for industrial CT: a full 18650 battery cell with 1.7 billion voxels, streamed, with its own tour
- The 3D view fills its whole panel instead of a square in the middle
- The cut face of the clipping plane shows the slice at full resolution, also when the 3D view is a preview
- **Clipping plane** in the 3D menu: cuts the volume open at one of the slices, on the side facing you, and shows the grey values on the cut. Scrolling the slice moves the cut. Notes remember it.
- Scans streamed from the web get a much sharper 3D view: after the slices are in, up to 40 MB more are fetched for it
- Streamed scans no longer request the slices that fly past while scrolling fast or gliding to a note
- Going from note to note in a streamed scan loads only the slices shown; their neighbours follow once you scroll
- The sample scan opens with a short tour: five notes that glide from the skin to the inside of the bone
- Notes are marked in the 3D view as well as in the slices, and remember how far the 3D view was moved sideways
- Fixed the notes panel running off the bottom of the window
- Low and Mid 3D resolution keep thin wires, inclusions and small pores visible: maximum and minimum projections now use the brightest and darkest voxel of each block instead of the average. Features look up to one block thicker than they are.
- Fixed "Graphics device lost" in browsers without WebGPU, at some 3D view angles
- Outdated stored copies of large files are removed automatically

## 1.0.0

The first release of VXL View, a rewrite of the [CTViewer](https://github.com/RioBao/CTViewer) beta. Try it at [vxlview.com](https://vxlview.com).

### Viewing
- Three slice views and a 3D view, drawn with WebGPU, or WebGL 2 where WebGPU is missing
- 3D as maximum, minimum or average intensity, or as compositing with colour presets and lighting (WebGPU only)
- The centre slice appears before the rest of the file is read, and files larger than memory are streamed from disk

### Files
- Opens RAW with metadata, DICOM (series, multi-frame and enhanced), NIfTI, TIFF, common image formats and VXL
- Files stay on your computer
- A sample scan of a desert iguana to try the viewer with (see [its credit and license](public/samples/LICENSE.txt))
- The VXL format streams a scan from any web host with Range support, one request per slice; a command-line packer creates the files

### Inspection
- Ruler in mm, or in voxels when the file has no voxel size, which can then be entered
- Regions by brush, threshold or region growing, with volume and grey value statistics
- Notes pinned to a voxel
- Export of the scan, regions, notes and view as one `.zip` that opens in the viewer

### Known limits
- Compressed and big-endian DICOM files are not supported
- Tested in Chrome on Windows; Firefox, Safari and phones have not been tested yet
- Re-opening exports larger than about 2 GB has not been tested
- Not a medical device: not intended for diagnosis or any other clinical use
