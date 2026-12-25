# Contributing

Bug reports, format samples and pull requests are welcome. For larger changes,
open an issue first so we can agree on the approach.

## Setup

Node 22 or newer, and a browser with WebGPU (current Chrome or Edge).

```bash
npm install
npm run sample   # writes a small synthetic scan to testdata/sample/
npm run dev
```

Before opening a pull request:

```bash
npm run build      # type check + production build
npm test           # VXL format and file loader self-tests
```

Loading speed matters here. For changes to loading or rendering, compare with
`npm run bench` (see the header of `tools/bench/load-bench.mjs`). After changing a
shader or renderer, check that WebGPU and WebGL still draw the same pictures with
`node tools/bench/verify-webgl.mjs testdata/sample/sample.raw testdata/sample/sample.json`.

## Guidelines

- Vanilla TypeScript in strict mode; no UI framework. Avoid new runtime dependencies.
- If you add one, or a font, add its license to `public/THIRD-PARTY-NOTICES.txt`.
- See `docs/ui-style-guide.md` for UI changes.
- Never commit scans you don't have the right to publish, or any patient data.
  Keep local test data in `testdata/`, which git ignores.

## License of contributions

Contributions are accepted under Apache-2.0, the license of this project.
