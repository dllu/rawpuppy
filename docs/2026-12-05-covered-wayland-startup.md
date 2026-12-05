# Opening a RAW behind a fullscreen window

Sway can pause frame callbacks while another application covers the editor.
The SDR color handshake used to fail permanently if the next poll came more
than three seconds after binding the Wayland surface. It now keeps the pending
registry, capability, and image-description state until the compositor replies.
Protocol errors still reach the editor.

The photo worker publishes the decoded document and begins Bayer reconstruction
with the saved settings while the canvas waits for its first preview. The
renderer retains the prepared source for that preview. A queued replacement
document or preview takes priority. A failed preparation is reported on the
first matching preview so the user can change the reconstruction settings.

## Verification

In an isolated Sway session, a fullscreen GTK window kept focus while Rawpuppy
opened an uncached 96 × 72 Bayer DNG. TensorRT completed reconstruction while
Sway reported the editor as hidden and unfocused. Revealing the editor displayed
the photograph without a timeout dialog.

On a color-managed headless Weston compositor, the native surface probe delayed
its first poll by four seconds. The protocol trace recorded the sRGB image
description being applied, and the probe reported a tagged surface. Run the probe
with `--delay-first-poll` to repeat that check.

The worker regression test opens a Bayer document and receives reconstruction
progress without submitting any canvas work. An incompatible embedded lens
calibration exercises error delivery when the first preview is requested.
