# Streamlined UI, non-blocking workflows, and live progress indicators

The native editor now keeps UI interaction responsive across slow RAW decoding,
initial GPU compilation, full-resolution exports, analysis passes, and slider/viewport
interaction, while showing clear animated progress indicators whenever work is in flight.

## Non-blocking architecture and cancellation

- **Dedicated background export lane (`export_worker`)**: Full-resolution exports now
  run on their own background thread with a short-lived `Renderer` that is dropped on
  completion. Exporting no longer sets the foreground busy lock or blocks preview
  renders, panning, zooming, slider edits, or undo/redo.
- **Off-thread native file dialogs**: On Linux and Windows, `Open…`, `Export…`, and
  `Choose display profile…` run `rfd::FileDialog` on a background thread so window
  repaints and background progress bars stay alive while the OS dialog is open.
- **Out-of-band progress and cooperative cancellation**: Workers emit structured
  stage/fraction progress updates on a dedicated channel (`ProgressUpdate`). Long
  foreground tasks (perspective detection, auto-crop, AgX level estimation, colour
  calibration, and AI fills) support immediate cancellation via the floating `Cancel`
  button or `Esc`, setting a shared `AtomicBool` and discarding late replies cleanly.
- **Content-addressed CUDA PTX cache**: `SystemCuda` caches compiled NVRTC PTX modules
  in `~/.cache/rawpuppy/ptx/` keyed by `SHA-256(arch, source)`, avoiding repeated
  multi-second cold kernel compilation on launch and background exports while falling
  back cleanly if a cached module fails to load.

## Responsive previews and frame-time cleanup

- **Live monotonic intermediate previews**: `Editor::poll` now displays completed
  preview frames monotonically for the active document and compare mode even when a
  newer edit generation is already queued, eliminating frozen previews during
  continuous slider drags and panning.
- **Interactive draft + full-resolution refinement**: While actively dragging or
  scrolling on viewports larger than 768 px, the editor requests a fast scaled draft
  (deferring navigator thumbnail rebuilds) and automatically refines to full display
  resolution 160 ms after interaction settles.
- **Faster per-frame UI and histogram work**: Replaced the per-tile canvas checkerboard
  loop (thousands of quads per frame on large displays) with a single tiled 2×2
  repeating texture quad, cached AI fill staleness per edit generation, and bounded
  histogram sampling on high-resolution previews.

## Visible loading indicators and streamlined controls

- **Animated loading bars and overlays (`src/gui/activity.rs`)**:
  - Edge-to-edge 3 px animated activity strip at the top of the canvas for any active
    operation (determinate for Joint AI tiles and multi-step jobs, smooth sweeping bar
    for indeterminate steps).
  - Centered loading cards with spinner, stage label, elapsed timer, and progress bar
    while decoding a photograph or rendering the first preview.
  - Non-blocking floating pills for active foreground tasks (with `Cancel`), Joint AI
    tile progress (`done/total`), slow preview updates (>120 ms debounce to prevent
    flicker on fast GPU frames), and background exports (also badged in the toolbar).
  - Inline status bar progress bar with cleanly left-aligned status text and
    right-aligned shortcut hints.
- **Streamlined toolbar, sidebar, and sliders**:
  - Unified grouped pill containers in the canvas bar with live zoom percentage, plus a
    save-state dot beside the filename in the top toolbar.
  - Card-framed sidebar modules with warm amber active-edit dots, workspace filter tabs
    (`All`, `Develop`, `Geometry`, `Retouch`), and per-section reset buttons for Light,
    Color calibration, Detail, and Split toning.
  - Double-clicking any slider track or label resets it to its neutral default, with a
    subtle modified indicator dot next to adjusted controls.

## Validation

- Added 7 unit tests in `src/gui/tests/responsiveness.rs` covering monotonic live
  intermediate previews, draft-to-full refinement, non-blocking background export with
  progress updates, `Esc` cancellation of slow tasks, double-click slider reset,
  multi-stage `export_worker` progress, and rendering every activity overlay state.
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings -A clippy::manual_range_contains`,
  `cargo clippy --all-features --lib --tests -- -D warnings -A clippy::manual_range_contains`,
  and `cargo test` (87 library tests + full integration test suite) all passed.
- Verified visually under an isolated headless Sway Wayland session (`1440×960`) on a
  temporary copy of a 101.8 MP Fujifilm GFX 100S `.raf` (without modifying `~/pictures/raw`
  or user preferences): confirmed decoding card, initial preview card, and rendered
  458 ms CUDA system-memory preview with aligned status bar and streamlined controls.
