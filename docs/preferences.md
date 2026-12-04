# Editor preferences

The editor creates `rawpuppy/config.toml` in the platform's user configuration
directory on first launch:

| Platform | Location |
| --- | --- |
| Linux | `$XDG_CONFIG_HOME/rawpuppy/config.toml`, or `~/.config/rawpuppy/config.toml` |
| macOS | `~/Library/Application Support/rawpuppy/config.toml` |
| Windows | `%APPDATA%\rawpuppy\config.toml` |

**Preferences…** changes font size and sidebar width.
Font and width values use logical points, so monitor scaling still applies.
Dragging the sidebar divider also saves its width. Light starts open. Click a
section header to change its state for the session.
The sidebar scrolls whenever the visible controls exceed the window height.

The initial configuration is:

```toml
[ui]
font_size = 18.0
sidebar_width = 420.0

[defaults.light]
exposure = 0.7
vignette = [0.0, 0.0]

[defaults.color]
saturation = 1.05

[defaults.detail]
sharpen = 0.2
sharpen_radius = 1.2
sharpen_threshold = 0.5
local_contrast = 0.0 # signed gain relative to the neutral 100% Detail setting

[defaults.detail.local]
mode = "local_laplacian"
shadows = 1.0
highlights = 1.0
midtone_range = 0.5
coarseness = 50.0
contrast = 20.0

[defaults.sensor]
hot_pixels = false
original_luma_percent = 0.0
# Omit reconstruction_preset to use Fast.
# reconstruction_preset = "quality"
# Omit denoise_iso to follow the camera ISO.
# denoise_iso = 1600
# Omit recover_highlights for automatic selection: enabled for integer RAWs.
# recover_highlights = true
```

**Save as default** in Light, Tone mapping, Detail and Sensor saves the
corresponding values for future photos. Light saves exposure and vignetting;
Tone mapping saves saturation. Detail saves sharpening amount, radius and threshold, the local contrast mode, and the settings for both modes. Sensor saves the reconstruction preset, original luma percentage, hot-pixel
correction, denoising ISO override and highlight recovery setting.
Illuminant, channel calibration, geometry, graduated filters, retouch and generated
fills remain photo-specific.

These defaults apply when the editor opens a photo without a Rawpuppy sidecar,
and when **Reset all edits** is used. Saving defaults does not change the current
photo or its undo history. Existing sidecars keep their exact saved recipes.
The CLI's recipe and export behavior remains independent of editor preferences.

Configuration tables and individual values can be omitted to use factory defaults.
Hand edits take effect on the next launch. Invalid configuration produces a visible
error with the file location; the editor starts with factory settings and leaves
the file intact until settings are saved from the UI. Saves validate the settings
and replace the file atomically.

Slider tracks fill the sidebar width, with labels and numeric inputs above them.
Exposure dragging covers −4 to +4 EV; its numeric input accepts −32 to +32 EV.
Displaying values outside a slider's track never clamps them. Rotation dragging
covers −5° to +5°, with unrestricted numeric entry. The **Grid** menu above the
image contains visibility and style controls; `G` toggles visibility directly.
