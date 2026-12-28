# Changelog

## Unreleased

- Touch: swipe through the slices or use the tool that is on, turn the 3D view with one finger, zoom and move with two, double-tap to enlarge a view
- A layout for phones: tools along the bottom, panels below the views instead of over them. Segmentation needs a larger screen.
- Narrow windows keep the 2 by 2 views instead of four strips

## 1.1.0

### 3D view
- **Isosurface**, a shaded surface. The iso value starts at the material edges found in the scan; one slider changes it.
- **Clipping plane** at any of the three slices, on the side facing you. The cut face shows the slice at full resolution, scrolling the slice moves the cut, and notes remember it.
- The 3D view fills its whole panel instead of a square in the middle
- It stays fluid on slow computers: it draws fewer pixels while moving and sharpens when it rests
- One menu chooses the view: Isosurface, Sum projection, MIP or MinIP. Quality, Mode, Gamma, Transfer Function and Lighting are gone.
- Sum projection replaces Average. It adds up the grey values above background along each ray, so thickness counts. Values below the material threshold are faded down to suppress noise, so it is not quantitative.
- Isosurface replaces Compositing, which could hang the GPU. Saved views that used it open as Isosurface.
- Low and Mid resolution keep thin wires, inclusions and small pores visible in MIP and MinIP. Features look up to one block thicker than they are.

### Streaming
- Scans streamed from the web get a much sharper 3D view: after the slices are in, up to 40 MB more are fetched for it
- Slices that fly past while scrolling fast or gliding to a note are no longer requested
- Going from note to note loads only the slices shown; their neighbours follow once you scroll

### Panels and buttons
- Panels have a close button and stay open until you close them. Esc closes one thing at a time, the latest first, and also ends the ruler. The pins are gone.
- Fewer buttons: **View** holds zoom, crosshairs, rotate and reset; **Contrast** holds the histogram
- Drag a box on a slice to set the contrast as soon as **Contrast** is open, also while Segmentation, Notes or the ruler is on
- Clearer icons for rotate, reset, segmentation, brush and threshold
- The About box shows the version and links to the controls, the changes and a place to report problems

### Samples and notes
- A second sample, for industrial CT: a battery cell with 1.7 billion voxels, streamed
- Both samples open with a guided tour: notes that glide from one view to the next
- Notes are marked in the 3D view as well as in the slices, and remember how far the 3D view was moved sideways
- A clearer start screen, with pictures of the samples and a short privacy notice

### Fixes
- "Graphics device lost" in browsers without WebGPU, at some 3D view angles
- The notes panel ran off the bottom of the window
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
