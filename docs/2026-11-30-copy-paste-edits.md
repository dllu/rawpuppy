# Copy and paste edits

Click **Copy edits** below the navigator, open another photograph, and click **Paste edits**. The arrow beside either button opens a module checklist. For example, copy Light and Detail from one photograph, then paste just Light onto another. The paste checklist shows the source filename and the copied modules that apply to the destination.

Copy captures the current settings, including unsaved adjustments. Rawpuppy atomically replaces a single `rawpuppy/copied-edits.xmp` file in the user cache, so separate editor windows can share it and the source window can close. Reading and writing run in the background. A paste updates the preview, enters the destination’s undo history as one step, and uses its normal sidecar autosave.

The module names match the sidebar. Crop & geometry includes lens settings and perspective guides. Light includes the graduated filter. Retouch includes clone and heal strokes in normalized coordinates. Generated fills belong to their source photograph. The destination keeps its own generated layers and can regenerate them when preceding edits change. A destination that cannot render the copied embedded lens correction or illuminant keeps its own setting for that part.

Two native editor instances on Linux verified selective copy, selective paste, ordinary paste, autosave and Undo using separate PNGs and sidecars. Document tests cover partial selections, repeated pastes, missing camera profiles, photo-bound fills, invalid clipboard data and switching photos during a read.
