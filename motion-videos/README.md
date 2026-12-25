# Explainer videos for AI from First Principles

Motion-graphics explainers for the documentation site in `../docs/`. Built with
Remotion 4 (1920×1080, 30 fps), matching the page's editorial palette and type.

## Compositions

| Composition ID | Length | Covers | Output |
| --- | --- | --- | --- |
| `PrefillDecode` | 840 frames · 28 s | §2 prefill vs decode, the bandwidth ceiling | `out/prefill-decode.mp4` |
| `Roofline` | 850 frames · 28.3 s | §4 memory roof, compute roof, ridge, batching, quantization, prefill | `out/roofline.mp4` |
| `ContinuousBatching` | 850 frames · 28.3 s | §9 request-level waste, per-step scheduling, Orca result | `out/continuous-batching.mp4` |

`out/` holds the 1080p masters and poster stills and is git-ignored;
re-render any time.

## Web versions in the docs page

The three videos are embedded under the matching diagrams in
`../docs/index.html` (§2, §4, §9) inside a collapsed `<details>` block, so
nothing loads until the reader opens or plays it.

- Format: MP4, H.264 High, yuv420p, 30 fps, `+faststart`, no audio.
- Web encode: 1280×720, CRF 24 → ~0.8–1.0 MB each (~2.7 MB total) versus
  ~3.0–3.7 MB for the 1080p masters. H.264 is used because it plays everywhere
  with hardware decode; a VP9 WebM test at the same size was not smaller
  enough to justify a second format.
- Files: `../docs/assets/videos/{roofline,prefill-decode,continuous-batching}.mp4`
  plus 1280×720 JPEG posters.
- Re-encode after rendering the masters:

```bash
npm run encode:web
```

## Commands

```bash
npm run dev            # open Remotion Studio (preview + scrub timeline)
npm run render:prefill-decode
npm run render:roofline
npm run render:continuous-batching
npm run lint           # eslint + tsc
```

Render a single frame while iterating:

```bash
npx remotion still Roofline out/frame.png --frame=800
```

## Source layout

- `src/Root.tsx` — registers the three compositions in the `Explainer` folder.
- `src/theme.ts` — palette, type stacks, 1920×1080 constants.
- `src/components/SceneFrame.tsx` — shared backdrop, header, title card and
  step-caption frame (`Interactive` titles/captions are editable in Studio).
- `src/videos/*.tsx` — one composition per file; each is a `Series` of scenes
  driven by `useCurrentFrame()` + `interpolate()` (no CSS animations).
  Titles, cards and captions are `Interactive` markup; the frame-computed
  diagram internals (bars, arcs, moving scan/dots) are plain programmatic SVG.

## Notes

- Every number on screen comes from the documents: Llama-3-8B on one H100
  (80 GB, 3.35 TB/s, ~989 TFLOP/s bf16, 295 FLOP/byte ridge), 4k prompt,
  512 output tokens, 128 KiB/token KV, Orca ~37× on GPT-3-175B.
- Remotion license: free for individuals and companies of up to 3 people;
  larger companies need a paid license (https://www.remotion.dev/docs/license).
