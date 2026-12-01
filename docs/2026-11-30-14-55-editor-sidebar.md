# Editor sidebar and progress layout

The sidebar lists Sensor, Crop & geometry, Light, Color calibration, Tone mapping,
Retouch, Display curve, Split toning, AI removal & corner fill, Detail, and Output
& display in processing order. Geometry groups embedded and manual lens corrections
first, followed by Straighten & rotate, Perspective, Advanced geometry, and Crop.

Light starts open. Section headers keep the photographer’s choices through window
resizes, tool changes and photo switches. The editor accepts older preferences with
`expand_sections` and drops that setting on the next save. Delete on a selected
perspective guide also works with its sidebar section closed.

Module bodies and nested controls share equal horizontal insets. Actions use a
common button height and corner treatment, including the full-width Reset all edits
button. The Navigator zoom menu shows the current percentage and offers Fit to
screen and Actual pixels. The status bar gives its width to activity and status
messages. Shortcut hints are available on the relevant controls.

The opening card wraps the filename beside the spinner and reserves space for the
timer on the stage row. Progress messages in the foreground task and export overlays
also yield space to their timers and actions.

Verified the loading card with a long filename in isolated native windows on Linux.
Checked geometry order, the expanded AI controls, and switching between fit and
100% through the Navigator. The default Rust test suite, formatting checks and
all-feature Clippy checks passed. Widget tests cover the timer geometry, manual
section state across tool and window changes, and undoable guide deletion.

## Filename wrapping

The opening card now puts the filename on its own line below the heading.
Monospace text fills the available width and can break at any character.
The timestamped RAF name with a hash suffix from the report fits on two lines
at the default font size. A native window check and a widget test verified
that layout with the elapsed timer visible.
