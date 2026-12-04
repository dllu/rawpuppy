//! Direct manipulation of corrected crops and lens-corrected perspective evidence.
use super::{
    sliders::{linear_slider, slider},
    *,
};
use crate::{
    edits::{CameraIntrinsics, GuideAxis, PerspectiveGuide},
    geometry::{FULL_FRAME, Geometry, subrect},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Grid {
    #[default]
    None,
    Thirds,
    Golden,
    Diagonals,
    Center,
    Architecture,
}
impl Grid {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Thirds => "Rule of thirds",
            Self::Golden => "Golden ratio",
            Self::Diagonals => "Diagonals",
            Self::Center => "Center",
            Self::Architecture => "Architecture",
        }
    }
}
// Presets are ordered from square to panoramic. The sidecar stores the
// physical aspect ratio, so preset order and labels can change independently.
const CROP_PRESETS: &[(&str, f32)] = &[
    ("1:1", 1.),
    ("10×8 print", 2445. / 2032.),
    ("5:4", 5. / 4.),
    ("14:11 · Print", 14. / 11.),
    ("45:35 · Portrait print", 45. / 35.),
    ("22:17 · US Letter", 22. / 17.),
    ("4:3", 4. / 3.),
    ("7:5", 7. / 5.),
    ("A-series paper", std::f32::consts::SQRT_2),
    ("3:2", 3. / 2.),
    ("16:10", 16. / 10.),
    ("Golden ratio", std::f32::consts::GOLDEN_RATIO),
    ("16:9", 16. / 9.),
    ("1.85:1 · Widescreen", 1.85),
    ("1.91:1", 1080. / 566.),
    ("2:1 · Univisium", 2.),
    ("2.35:1 · CinemaScope", 2.35),
    ("2.37:1 · 21:9 ultrawide", 2.37),
    ("2.39:1 · Anamorphic", 2.39),
    ("65:24 · XPan", 65. / 24.),
    ("3:1 · Panorama", 3.),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Aspect {
    #[default]
    Free,
    Original,
    Preset(usize),
    Custom,
}

impl Aspect {
    fn choices() -> impl Iterator<Item = Self> {
        [Self::Free, Self::Original]
            .into_iter()
            .chain((0..CROP_PRESETS.len()).map(Self::Preset))
    }

    fn label(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Original => "Original",
            Self::Preset(index) => CROP_PRESETS[index].0,
            Self::Custom => "Custom",
        }
    }

    fn ratio(self, width: usize, height: usize) -> Option<f32> {
        match self {
            Self::Original => Some(width as f32 / height as f32),
            Self::Preset(index) => Some(CROP_PRESETS[index].1),
            Self::Free | Self::Custom => None,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum AutoCrop {
    #[default]
    Off,
    Area,
    Aspect,
}

pub(super) struct Framing {
    pub grid: Grid,
    pub show_grid: bool,
    pub fine_grid: bool,
    pub render_crop: [f32; 4],
    bounds: Option<BoundsCache>,
    aspect: Aspect,
    portrait: bool,
    auto_crop: AutoCrop,
    pub selected: Option<usize>,
    axis: GuideAxis,
    crop_drag: Option<CropDrag>,
    guide_drag: Option<GuideDrag>,
}
impl Default for Framing {
    fn default() -> Self {
        Self {
            grid: Grid::Thirds,
            show_grid: false,
            fine_grid: false,
            render_crop: FULL_FRAME,
            bounds: None,
            aspect: Aspect::Free,
            portrait: false,
            auto_crop: AutoCrop::Off,
            selected: None,
            axis: GuideAxis::Vertical,
            crop_drag: None,
            guide_drag: None,
        }
    }
}
struct BoundsCache {
    transform: [f32; 11],
    lens: LensEdits,
    direct_ca: bool,
    bounds: [f32; 4],
}

impl Framing {
    fn transform(edits: &Edits) -> [f32; 11] {
        let g = &edits.geometry;
        [
            g.yaw,
            g.pitch,
            g.rotation,
            g.field_of_view,
            g.scale,
            g.shift[0],
            g.shift[1],
            g.distortion[0],
            g.distortion[1],
            g.chromatic_aberration[0],
            g.chromatic_aberration[1],
        ]
    }

    pub(super) fn follow_full_crop(
        &mut self,
        image: &SensorImage,
        previous: &Edits,
        edits: &mut Edits,
    ) {
        let crop = previous.geometry.crop;
        if previous.geometry.crop_aspect.is_some()
            || edits.geometry.crop_aspect.is_some()
            || edits.geometry.crop != crop
            || (previous.lens == edits.lens
                && previous.raw.reconstruction_preset == edits.raw.reconstruction_preset
                && Self::transform(previous) == Self::transform(edits))
        {
            return;
        }
        let old_bounds = self.corrected_bounds(image, previous);
        if crop == FULL_FRAME || crop == old_bounds {
            let bounds = self.corrected_bounds(image, edits);
            if bounds != old_bounds {
                edits.geometry.crop = bounds;
            }
        }
    }

    pub(super) fn corrected_bounds(&mut self, image: &SensorImage, edits: &Edits) -> [f32; 4] {
        let transform = Self::transform(edits);
        let direct_ca =
            edits.raw.reconstruction_preset == crate::edits::ReconstructionPreset::DirectCa;
        if let Some(cache) = &self.bounds
            && cache.transform == transform
            && cache.lens == edits.lens
            && cache.direct_ca == direct_ca
        {
            return cache.bounds;
        }
        let bounds = Geometry::for_image(image, edits)
            .and_then(|geometry| geometry.corrected_bounds())
            .unwrap_or(FULL_FRAME);
        self.bounds = Some(BoundsCache {
            transform,
            lens: edits.lens.clone(),
            direct_ca,
            bounds,
        });
        bounds
    }

    pub(super) fn editing_bounds(
        &mut self,
        image: &SensorImage,
        edits: &Edits,
        allow_padding: bool,
    ) -> [f32; 4] {
        let [x, y, width, height] = self.corrected_bounds(image, edits);
        // Leave room to compose into transparent space for a later corner fill.
        let padding = if allow_padding { 0.05 } else { 0. };
        let [pad_x, pad_y] = [width * padding, height * padding];
        let [cx, cy, cw, ch] = edits.geometry.crop;
        // Include the existing crop so one can still resize its handles when
        // a previously saved frame extends into a transparent area.
        let left = (x - pad_x).min(cx);
        let top = (y - pad_y).min(cy);
        [
            left,
            top,
            (x + width + pad_x).max(cx + cw) - left,
            (y + height + pad_y).max(cy + ch) - top,
        ]
    }

    pub fn cancel_drag(&mut self) {
        self.crop_drag = None;
        self.guide_drag = None;
    }
    pub fn sync_aspect(&mut self, ratio: Option<f32>, width: usize, height: usize) {
        let Some(ratio) = ratio else {
            self.aspect = Aspect::Free;
            self.portrait = false;
            if self.auto_crop == AutoCrop::Aspect {
                self.auto_crop = AutoCrop::Off;
            }
            return;
        };
        self.aspect = Aspect::Custom;
        self.portrait = false;
        for aspect in Aspect::choices() {
            let Some(value) = aspect.ratio(width, height) else {
                continue;
            };
            if (value - ratio).abs() < 1e-5 {
                self.aspect = aspect;
                self.portrait = false;
                return;
            }
            if (1. / value - ratio).abs() < 1e-5 {
                self.aspect = aspect;
                self.portrait = true;
                return;
            }
        }
    }
    pub fn dragging(&self) -> bool {
        self.crop_drag.is_some() || self.guide_drag.is_some()
    }
    pub fn crop_constraint(&self, aspect: Option<f32>) -> Option<crate::crop::Constraint> {
        match self.auto_crop {
            AutoCrop::Off => None,
            AutoCrop::Area => Some(crate::crop::Constraint::LargestArea),
            AutoCrop::Aspect => aspect.map(crate::crop::Constraint::Aspect),
        }
    }
}
struct CropDrag {
    handle: usize,
    bounds: [f32; 4],
    start: [f32; 2],
    crop: [f32; 4],
}
struct GuideDrag {
    index: Option<usize>,
    endpoint: Option<usize>,
    start: [f32; 2],
    original: PerspectiveGuide,
}

fn edit_terms<const N: usize>(
    ui: &mut egui::Ui,
    name: &str,
    terms: &[&str; N],
    values: &mut [f32; N],
    speed: f64,
) -> bool {
    ui.label(name);
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        for (term, value) in terms.iter().zip(values) {
            ui.label(*term);
            changed |= ui
                .add(egui::DragValue::new(value).speed(speed).max_decimals(7))
                .changed();
        }
    });
    changed
}

impl Editor {
    pub(super) fn sync_framing_aspect(&mut self) {
        if let Some(image) = &self.image {
            self.framing.sync_aspect(
                self.edits.geometry.crop_aspect,
                image.metadata.width,
                image.metadata.height,
            );
        }
    }
    pub(super) fn framing_controls(&mut self, ui: &mut egui::Ui) {
        let Some(image) = self.image.clone() else {
            return;
        };

        egui::CollapsingHeader::new("Lens corrections")
            .show_unindented(ui, |ui| self.lens_controls(ui, &image));
        egui::CollapsingHeader::new("Straighten & rotate")
            .show_unindented(ui, |ui| self.rotation_controls(ui));
        egui::CollapsingHeader::new("Perspective")
            .show_unindented(ui, |ui| self.perspective_controls(ui, &image));
        egui::CollapsingHeader::new("Advanced geometry")
            .show_unindented(ui, |ui| self.advanced_geometry_controls(ui));
        egui::CollapsingHeader::new("Crop")
            .show_unindented(ui, |ui| self.crop_controls(ui, &image));
    }

    fn lens_controls(&mut self, ui: &mut egui::Ui, image: &SensorImage) {
        if let Some(name) = image.metadata.lens_model.as_ref() {
            ui.label(egui::RichText::new(name).small().color(Color32::GRAY));
        }
        let empty = crate::lens::LensProfile::default();
        let profile = image.metadata.lens_profile.as_ref().unwrap_or(&empty);
        let edits = &mut self.edits.lens;
        let label = |mode| match mode {
            LensMode::Off => "Off",
            LensMode::Auto => "Automatic",
            LensMode::EmbeddedV1 => "Embedded",
            LensMode::Lensfun => "Lensfun",
            LensMode::Manual => "Manual",
        };
        let mut mode = edits.mode;
        egui::ComboBox::from_label("Profile source")
            .selected_text(label(mode))
            .show_ui(ui, |ui| {
                for source in [
                    LensMode::Auto,
                    LensMode::EmbeddedV1,
                    LensMode::Lensfun,
                    LensMode::Manual,
                    LensMode::Off,
                ] {
                    ui.add_enabled_ui(
                        source == LensMode::Off || profile.defaults(source).mode != LensMode::Off,
                        |ui| {
                            ui.selectable_value(&mut mode, source, label(source));
                        },
                    );
                }
            });
        if mode != edits.mode {
            *edits = profile.defaults(mode);
        }
        if mode != LensMode::Off {
            let available = profile.defaults(mode);
            let p = profile.polynomials(mode);
            if mode != LensMode::Manual
                && !p.is_empty()
                && let Some(lens) = &profile.lensfun
            {
                ui.small(format!("Lensfun · {} {}", lens.maker, lens.model));
            }
            for (name, enabled, selected, lensfun) in [
                (
                    "Distortion",
                    available.distortion,
                    &mut edits.distortion,
                    p.distortion.is_some(),
                ),
                (
                    if image.cfa.is_some()
                        && self.edits.raw.reconstruction_preset
                            == crate::edits::ReconstructionPreset::DirectCa
                    {
                        "CA calibration for Direct CA"
                    } else {
                        "Chromatic aberration"
                    },
                    available.chromatic_aberration,
                    &mut edits.chromatic_aberration,
                    p.tca.is_some(),
                ),
                (
                    "Vignetting",
                    available.vignette,
                    &mut edits.vignette,
                    p.vignette.is_some(),
                ),
            ] {
                let name = if mode == LensMode::Auto && enabled {
                    format!("{name} · {}", if lensfun { "Lensfun" } else { "embedded" })
                } else {
                    name.to_owned()
                };
                ui.add_enabled(
                    available.mode != LensMode::Off && enabled,
                    egui::Checkbox::new(selected, name),
                );
            }
            ui.checkbox(&mut edits.auto_frame, "Avoid camera correction gaps");
            if !p.is_empty() {
                ui.collapsing(
                    if mode == LensMode::Manual {
                        "Manual coefficients"
                    } else {
                        "Lensfun coefficients"
                    },
                    |ui| {
                        let overrides = &mut edits.overrides;
                        if let Some(base) = p.distortion {
                            let mut values = overrides.distortion.unwrap_or(base);
                            if edit_terms(
                                ui,
                                "Distortion scale",
                                &["r", "r²", "r³", "r⁴"],
                                &mut values,
                                0.0001,
                            ) {
                                overrides.distortion = (values != base).then_some(values);
                            }
                        }
                        if let Some(base) = p.tca {
                            let mut values = overrides.tca.unwrap_or(base);
                            let mut changed = false;
                            for (name, channel) in
                                ["Red scale", "Blue scale"].into_iter().zip(&mut values)
                            {
                                changed |= edit_terms(
                                    ui,
                                    name,
                                    &["constant", "r", "r²"],
                                    channel,
                                    0.000001,
                                );
                            }
                            if changed {
                                overrides.tca = (values != base).then_some(values);
                            }
                        }
                        if let Some(base) = p.vignette {
                            let mut values = overrides.vignette.unwrap_or(base);
                            if edit_terms(
                                ui,
                                "Transmission",
                                &["r²", "r⁴", "r⁶"],
                                &mut values,
                                0.0001,
                            ) {
                                overrides.vignette = (values != base).then_some(values);
                            }
                        }
                        if ui
                            .add_enabled(
                                !overrides.is_empty(),
                                egui::Button::new(if mode == LensMode::Manual {
                                    "Reset to neutral"
                                } else {
                                    "Reset to profile"
                                }),
                            )
                            .clicked()
                        {
                            *overrides = Default::default();
                        }
                    },
                );
            }
        }
        if let Some(error) = &image.metadata.lens_profile_error {
            ui.small("Some lens calibration data could not be read")
                .on_hover_text(error);
        }
        slider(
            ui,
            &mut self.edits.geometry.distortion[0],
            -0.5..=0.5,
            "Distortion",
            "",
        );
        slider(
            ui,
            &mut self.edits.geometry.distortion[1],
            -0.5..=0.5,
            "Distortion edge",
            "",
        );
        slider(
            ui,
            &mut self.edits.geometry.chromatic_aberration[0],
            -0.02..=0.02,
            "Red fringe",
            "",
        );
        slider(
            ui,
            &mut self.edits.geometry.chromatic_aberration[1],
            -0.02..=0.02,
            "Blue fringe",
            "",
        );
    }

    fn advanced_geometry_controls(&mut self, ui: &mut egui::Ui) {
        linear_slider(
            ui,
            &mut self.edits.geometry.pitch,
            -65.0..=65.0,
            -84.99..=84.99,
            "Pitch",
            "°",
        );
        linear_slider(
            ui,
            &mut self.edits.geometry.yaw,
            -65.0..=65.0,
            -84.99..=84.99,
            "Yaw",
            "°",
        );
        linear_slider(
            ui,
            &mut self.edits.geometry.field_of_view,
            10.0..=120.0,
            0.01..=174.99,
            "Field of view",
            "°",
        );
        linear_slider(
            ui,
            &mut self.edits.geometry.scale,
            0.5..=3.0,
            0.01..=32.,
            "Scale",
            "×",
        );
        #[cfg(feature = "sam3")]
        ui.checkbox(&mut self.perspective_mask, "Architecture mask (SAM 3)");
    }

    fn crop_controls(&mut self, ui: &mut egui::Ui, image: &SensorImage) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(self.tool == Tool::Crop, "Crop on image")
                .clicked()
            {
                self.toggle_tool(Tool::Crop);
            }
            if ui.button("Reset crop").clicked() {
                self.edits.geometry.crop = self.framing.corrected_bounds(image, &self.edits);
                self.edits.geometry.crop_aspect = None;
                self.sync_framing_aspect();
            }
        });
        let old = (self.framing.aspect, self.framing.portrait);
        ui.label("Aspect ratio");
        egui::ComboBox::from_id_salt("crop_aspect")
            .width(ui.available_width())
            .selected_text(self.framing.aspect.label())
            .height(420.)
            .show_ui(ui, |ui| {
                for aspect in Aspect::choices() {
                    ui.selectable_value(&mut self.framing.aspect, aspect, aspect.label());
                }
            });
        let preset_ratio = self
            .framing
            .aspect
            .ratio(image.metadata.width, image.metadata.height);
        if self.framing.aspect == Aspect::Free || preset_ratio == Some(1.) {
            self.framing.portrait = false;
        } else {
            ui.checkbox(&mut self.framing.portrait, "Swap width / height");
        }
        if old != (self.framing.aspect, self.framing.portrait) {
            let ratio = if self.framing.aspect == Aspect::Custom {
                self.edits.geometry.crop_aspect.map(|r| 1. / r)
            } else {
                preset_ratio.map(|r| if self.framing.portrait { 1. / r } else { r })
            };
            self.edits.geometry.crop_aspect = ratio;
            if ratio.is_none() && self.framing.auto_crop == AutoCrop::Aspect {
                self.framing.auto_crop = AutoCrop::Off;
            }
            if let Some(r) = ratio {
                self.edits.geometry.crop = fit_aspect(
                    self.edits.geometry.crop,
                    r * image.metadata.height as f32 / image.metadata.width as f32,
                );
            }
        }
        if let Some(ratio) = self.edits.geometry.crop_aspect {
            ui.label(egui::RichText::new(format!("Locked to {ratio:.3}:1")).small());
        }
        ui.horizontal(|ui| {
            if ui.button("Fit largest area").clicked() {
                self.auto_crop(crate::crop::Constraint::LargestArea);
            }
            if ui
                .add_enabled(
                    self.edits.geometry.crop_aspect.is_some(),
                    egui::Button::new("Fit aspect"),
                )
                .clicked()
            {
                self.auto_crop(crate::crop::Constraint::Aspect(
                    self.edits.geometry.crop_aspect.unwrap(),
                ));
            }
        });
        egui::ComboBox::from_label("After perspective")
            .selected_text(match self.framing.auto_crop {
                AutoCrop::Off => "Keep crop",
                AutoCrop::Area => "Fit largest area",
                AutoCrop::Aspect => "Fit locked aspect",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.framing.auto_crop, AutoCrop::Off, "Keep crop");
                ui.selectable_value(
                    &mut self.framing.auto_crop,
                    AutoCrop::Area,
                    "Fit largest area",
                );
                ui.add_enabled_ui(self.edits.geometry.crop_aspect.is_some(), |ui| {
                    ui.selectable_value(
                        &mut self.framing.auto_crop,
                        AutoCrop::Aspect,
                        "Fit locked aspect",
                    );
                });
            });
    }

    fn rotation_controls(&mut self, ui: &mut egui::Ui) {
        super::controls::angle_slider(ui, &mut self.edits.geometry.rotation, -5. ..=5., "Rotation");
        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.tool == Tool::Straighten, "Draw level line")
                .clicked()
            {
                self.toggle_tool(Tool::Straighten);
            }
            if ui.button("−90°").clicked() {
                self.edits.geometry.rotation =
                    crate::geometry::wrap_rotation(self.edits.geometry.rotation - 90.);
            }
            if ui.button("+90°").clicked() {
                self.edits.geometry.rotation =
                    crate::geometry::wrap_rotation(self.edits.geometry.rotation + 90.);
            }
        });
    }

    fn perspective_controls(&mut self, ui: &mut egui::Ui, image: &SensorImage) {
        use crate::perspective::Mode;
        let manual = self.tool == Tool::Perspective && !self.edits.geometry.guides.is_empty();
        ui.horizontal_wrapped(|ui| {
            for (mode, axis) in [
                (Mode::Vertical, "vertical"),
                (Mode::Horizontal, "horizontal"),
                (Mode::Both, "both"),
            ] {
                let action = if manual { "Apply" } else { "Auto" };
                if ui.button(format!("{action} {axis}")).clicked() {
                    self.start_perspective(mode, manual, true);
                }
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button("Find guides…")
                .on_hover_text("Detect lines to review before applying a correction")
                .clicked()
            {
                self.start_perspective(crate::perspective::Mode::Both, false, false);
            }
            if ui
                .selectable_label(self.tool == Tool::Perspective, "Edit guides")
                .clicked()
            {
                self.toggle_tool(Tool::Perspective);
            }
        });
        if self.tool == Tool::Perspective {
            ui.label(
                egui::RichText::new("Blue: vertical · amber: horizontal · gray: excluded").small(),
            );
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.framing.axis, GuideAxis::Vertical, "Draw vertical");
                ui.selectable_value(
                    &mut self.framing.axis,
                    GuideAxis::Horizontal,
                    "Draw horizontal",
                );
            });
            if let Some(index) = self
                .framing
                .selected
                .filter(|i| *i < self.edits.geometry.guides.len())
            {
                let guide = &mut self.edits.geometry.guides[index];
                ui.horizontal(|ui| {
                    ui.checkbox(&mut guide.enabled, "Use line");
                    ui.selectable_value(&mut guide.axis, GuideAxis::Vertical, "Vertical");
                    ui.selectable_value(&mut guide.axis, GuideAxis::Horizontal, "Horizontal");
                });
                if ui.button("Remove selected line").clicked() {
                    self.remove_guide(index);
                }
            }
        }
        egui::CollapsingHeader::new("Camera geometry")
            .show_unindented(ui, |ui| self.camera_controls(ui, image));
        let guides = &self.edits.geometry.guides;
        if !guides.is_empty() {
            ui.label(
                egui::RichText::new(format!(
                    "{} vertical · {} horizontal · {} excluded",
                    guides
                        .iter()
                        .filter(|g| g.enabled && g.axis == GuideAxis::Vertical)
                        .count(),
                    guides
                        .iter()
                        .filter(|g| g.enabled && g.axis == GuideAxis::Horizontal)
                        .count(),
                    guides.iter().filter(|g| !g.enabled).count()
                ))
                .small(),
            );
            if ui.button("Clear guides").clicked() {
                self.edits.geometry.guides.clear();
                self.framing.selected = None;
            }
        }
        if let Some(message) = &self.perspective_status {
            ui.label(egui::RichText::new(message).small().color(Color32::GRAY));
        }
    }

    fn camera_controls(&mut self, ui: &mut egui::Ui, image: &SensorImage) {
        let m = &image.metadata;
        let detected = crate::perspective::camera_for_image(image);
        let mut camera = self.edits.geometry.camera.or(detected).unwrap_or_else(|| {
            let sensor_mm = [36., 24.];
            let width = sensor_mm[usize::from(m.width < m.height)];
            CameraIntrinsics {
                sensor_mm,
                focal_length_mm: width
                    / (2. * (self.edits.geometry.field_of_view.to_radians() * 0.5).tan()),
            }
        });
        let previous = camera;
        ui.horizontal(|ui| {
            ui.label("Focal length");
            ui.add(
                egui::DragValue::new(&mut camera.focal_length_mm)
                    .speed(0.5)
                    .range(1. ..=5000.)
                    .suffix(" mm"),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Sensor");
            for dimension in &mut camera.sensor_mm {
                ui.add(
                    egui::DragValue::new(dimension)
                        .speed(0.1)
                        .range(1. ..=500.)
                        .suffix(" mm"),
                );
            }
        });
        if detected.is_none() && self.edits.geometry.camera.is_none() {
            ui.label(
                egui::RichText::new("Set the sensor dimensions for your camera.")
                    .small()
                    .color(Color32::GRAY),
            );
        }
        if camera != previous {
            let frame = crate::lens::Correction::compile(
                m.lens_profile.as_ref(),
                &self.edits.lens,
                m.width,
                m.height,
            )
            .map_or(1., |c| c.frame_scale);
            if let Some(fov) = crate::perspective::camera_fov(camera, m.width, m.height, frame)
                .filter(|f| *f < 175.)
            {
                self.edits.geometry.camera = Some(camera);
                self.edits.geometry.field_of_view = fov;
            }
        }
    }

    pub(super) fn delete_selected_guide(&mut self) {
        if let Some(index) = self
            .framing
            .selected
            .filter(|&i| i < self.edits.geometry.guides.len())
        {
            let previous = self.edits.clone();
            self.remove_guide(index);
            self.remember(previous);
        }
    }

    fn remove_guide(&mut self, index: usize) {
        self.finish_edit_gesture();
        self.framing.guide_drag = None;
        self.edits.geometry.guides.remove(index);
        self.framing.selected = None;
    }

    pub(super) fn framing_overlay(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        rect: Rect,
        region: [f32; 4],
    ) {
        if (self.compare || self.busy.is_some()) && self.framing.dragging() {
            self.framing.cancel_drag();
            self.finish_edit_gesture();
        }
        if self.tool == Tool::Crop && !self.compare && self.busy.is_none() {
            self.crop_overlay(ui, response, rect, region);
        } else {
            let crop = to_screen_crop(rect, region, self.edits.geometry.crop);
            if self.framing.show_grid && !self.compare {
                draw_grid(
                    ui.painter().with_clip_rect(rect),
                    crop,
                    self.framing.grid,
                    self.framing.fine_grid,
                    self.fit_scale * self.zoom,
                );
            }
            if self.tool == Tool::Perspective
                && self.edits.geometry.crop != self.framing.render_crop
            {
                ui.painter().with_clip_rect(rect).rect_stroke(
                    crop,
                    0.,
                    egui::Stroke::new(1., ACCENT.gamma_multiply(0.6)),
                    egui::StrokeKind::Inside,
                );
            }
        }
        if self.tool == Tool::Perspective && !self.compare && self.busy.is_none() {
            self.guide_overlay(ui, response, rect, region);
        }
    }

    fn crop_overlay(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        rect: Rect,
        region: [f32; 4],
    ) {
        let at = |p: Pos2| from_screen(rect, region, p);
        if ui.input(|i| i.pointer.primary_pressed()) && response.is_pointer_button_down_on() {
            let p = ui.input(|i| i.pointer.press_origin()).unwrap();
            let crop_rect = to_screen_crop(rect, region, self.edits.geometry.crop);
            if let Some(handle) = crop_hit(crop_rect, p) {
                self.history.begin_gesture(self.edits.clone());
                self.framing.crop_drag = Some(CropDrag {
                    handle,
                    bounds: self.framing.render_crop,
                    start: at(p),
                    crop: self.edits.geometry.crop,
                });
            }
        }
        if let (Some(drag), Some(p)) = (&self.framing.crop_drag, response.interact_pointer_pos()) {
            let point = at(p);
            let m = &self.image.as_ref().unwrap().metadata;
            let ratio = self
                .edits
                .geometry
                .crop_aspect
                .map(|r| r * m.height as f32 / m.width as f32);
            let [x, y, width, height] = drag.bounds;
            let c = drag.crop;
            let crop = subrect(
                drag.bounds,
                resize_crop(
                    [
                        (c[0] - x) / width,
                        (c[1] - y) / height,
                        (c[2] / width).min(1.),
                        (c[3] / height).min(1.),
                    ],
                    [
                        (point[0] - drag.start[0]) / width,
                        (point[1] - drag.start[1]) / height,
                    ],
                    drag.handle,
                    ratio.map(|r| r * height / width),
                ),
            );
            if crop != self.edits.geometry.crop {
                self.edits.geometry.crop = crop;
                self.changed();
            }
        }
        if !ui.input(|i| i.pointer.primary_down()) && self.framing.crop_drag.take().is_some() {
            self.finish_edit_gesture();
        }
        let crop = to_screen_crop(rect, region, self.edits.geometry.crop);
        let painter = ui.painter().with_clip_rect(rect);
        for shade in [
            Rect::from_min_max(rect.min, Pos2::new(rect.right(), crop.top())),
            Rect::from_min_max(Pos2::new(rect.left(), crop.bottom()), rect.max),
            Rect::from_min_max(Pos2::new(rect.left(), crop.top()), crop.left_bottom()),
            Rect::from_min_max(crop.right_top(), Pos2::new(rect.right(), crop.bottom())),
        ] {
            if shade.is_positive() {
                painter.rect_filled(shade.intersect(rect), 0., Color32::from_black_alpha(135));
            }
        }
        if self.framing.show_grid {
            draw_grid(
                painter.clone(),
                crop,
                self.framing.grid,
                self.framing.fine_grid,
                self.fit_scale * self.zoom,
            );
        }
        painter.rect_stroke(
            crop,
            0.,
            egui::Stroke::new(1.5, ACCENT),
            egui::StrokeKind::Inside,
        );
        for point in crop_handles(crop) {
            painter.rect_filled(
                Rect::from_center_size(point, Vec2::splat(7.)),
                1.,
                Color32::WHITE,
            );
        }
        if response.hovered()
            && let Some(p) = response.hover_pos()
            && let Some(handle) = crop_hit(crop, p)
        {
            ui.ctx().set_cursor_icon(match handle {
                0 | 4 => egui::CursorIcon::ResizeNwSe,
                2 | 6 => egui::CursorIcon::ResizeNeSw,
                1 | 5 => egui::CursorIcon::ResizeVertical,
                3 | 7 => egui::CursorIcon::ResizeHorizontal,
                _ => egui::CursorIcon::Move,
            });
        }
    }

    fn guide_overlay(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        rect: Rect,
        region: [f32; 4],
    ) {
        let m = &self.image.as_ref().unwrap().metadata;
        let Ok(geometry) =
            crate::geometry::Geometry::compile(&self.edits.geometry, m.width, m.height)
        else {
            return;
        };
        let Ok(inverse) = color::inverse(geometry.homography) else {
            return;
        };
        let screen = |p| project(inverse, p).map(|p| to_screen(rect, region, p));
        let source = |p: Pos2| project(geometry.homography, from_screen(rect, region, p));
        let hit = response
            .hover_pos()
            .and_then(|p| guide_hit(&self.edits.geometry.guides, p, &screen));
        if response.clicked_by(egui::PointerButton::Secondary)
            && let Some((index, _)) = hit
        {
            let previous = self.edits.clone();
            self.remove_guide(index);
            self.remember(previous);
        }
        if ui.input(|i| i.pointer.primary_pressed())
            && response.is_pointer_button_down_on()
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
            && let Some(start) = source(p)
        {
            let hit = guide_hit(&self.edits.geometry.guides, p, &screen);
            self.framing.selected = hit.map(|h| h.0);
            let original = hit.map_or(
                PerspectiveGuide {
                    start,
                    end: start,
                    axis: self.framing.axis,
                    enabled: true,
                },
                |h| self.edits.geometry.guides[h.0].clone(),
            );
            self.history.begin_gesture(self.edits.clone());
            self.framing.guide_drag = Some(GuideDrag {
                index: hit.map(|h| h.0),
                endpoint: hit.and_then(|h| h.1),
                start,
                original,
            });
        }
        if let Some(p) = response.interact_pointer_pos().and_then(source)
            && let Some(drag) = &mut self.framing.guide_drag
        {
            let mut guide = drag.original.clone();
            if drag.index.is_none() {
                guide.end = p;
            } else if let Some(endpoint) = drag.endpoint {
                if endpoint == 0 {
                    guide.start = p;
                } else {
                    guide.end = p;
                }
            } else {
                for (axis, value) in p.into_iter().enumerate() {
                    guide.start[axis] += value - drag.start[axis];
                    guide.end[axis] += value - drag.start[axis];
                }
            }
            let long = screen(guide.start)
                .zip(screen(guide.end))
                .is_some_and(|(a, b)| a.distance(b) >= 8.);
            if long {
                if let Some(index) = drag.index {
                    self.edits.geometry.guides[index] = guide;
                } else {
                    let index = self.edits.geometry.guides.len();
                    self.edits.geometry.guides.push(guide);
                    drag.index = Some(index);
                    drag.endpoint = Some(1);
                    self.framing.selected = Some(index);
                }
                self.changed();
            }
        }
        if !ui.input(|i| i.pointer.primary_down()) && self.framing.guide_drag.take().is_some() {
            self.finish_edit_gesture();
        }
        let painter = ui.painter().with_clip_rect(rect);
        for (i, guide) in self.edits.geometry.guides.iter().enumerate() {
            if let Some((a, b)) = screen(guide.start).zip(screen(guide.end)) {
                let selected = self.framing.selected == Some(i);
                let color = if !guide.enabled {
                    Color32::from_gray(105)
                } else if guide.axis == GuideAxis::Vertical {
                    Color32::from_rgb(110, 200, 245)
                } else {
                    Color32::from_rgb(245, 185, 95)
                };
                painter.line_segment(
                    [a, b],
                    egui::Stroke::new(if selected { 3. } else { 1.5 }, color),
                );
                if selected {
                    for point in [a, b] {
                        painter.circle_filled(point, 4., Color32::WHITE);
                        painter.circle_stroke(point, 5., egui::Stroke::new(1., color));
                    }
                }
            }
        }
        if response.hovered() {
            ui.ctx().set_cursor_icon(if hit.is_some() {
                egui::CursorIcon::Grab
            } else {
                egui::CursorIcon::Crosshair
            });
        }
    }
}

fn project(matrix: color::Matrix, p: [f32; 2]) -> Option<[f32; 2]> {
    let p = color::apply(matrix, [p[0], p[1], 1.]);
    (p[2] > 1e-6 && p.iter().all(|v| v.is_finite())).then(|| [p[0] / p[2], p[1] / p[2]])
}
fn from_screen(rect: Rect, region: [f32; 4], p: Pos2) -> [f32; 2] {
    [
        region[0] + (p.x - rect.left()) / rect.width() * region[2],
        region[1] + (p.y - rect.top()) / rect.height() * region[3],
    ]
}
fn to_screen(rect: Rect, region: [f32; 4], p: [f32; 2]) -> Pos2 {
    Pos2::new(
        rect.left() + (p[0] - region[0]) / region[2] * rect.width(),
        rect.top() + (p[1] - region[1]) / region[3] * rect.height(),
    )
}
fn to_screen_crop(rect: Rect, region: [f32; 4], crop: [f32; 4]) -> Rect {
    Rect::from_min_max(
        to_screen(rect, region, [crop[0], crop[1]]),
        to_screen(rect, region, [crop[0] + crop[2], crop[1] + crop[3]]),
    )
}
fn guide_hit(
    guides: &[PerspectiveGuide],
    p: Pos2,
    screen: &impl Fn([f32; 2]) -> Option<Pos2>,
) -> Option<(usize, Option<usize>)> {
    guides
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let (a, b) = screen(g.start).zip(screen(g.end))?;
            let endpoint = if p.distance(a) < 9. {
                Some(0)
            } else if p.distance(b) < 9. {
                Some(1)
            } else {
                None
            };
            let vector = b - a;
            let t = ((p - a).dot(vector) / vector.length_sq().max(1.)).clamp(0., 1.);
            let distance = p.distance(a + vector * t);
            (endpoint.is_some() || distance < 7.).then_some((distance, i, endpoint))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i, e)| (i, e))
}
fn crop_handles(r: Rect) -> [Pos2; 8] {
    [
        r.left_top(),
        r.center_top(),
        r.right_top(),
        r.right_center(),
        r.right_bottom(),
        r.center_bottom(),
        r.left_bottom(),
        r.left_center(),
    ]
}
fn crop_hit(r: Rect, p: Pos2) -> Option<usize> {
    crop_handles(r)
        .iter()
        .position(|h| h.distance(p) < 10.)
        .or_else(|| {
            if (p.x - r.left()).abs() < 8. && (r.top()..=r.bottom()).contains(&p.y) {
                Some(7)
            } else if (p.x - r.right()).abs() < 8. && (r.top()..=r.bottom()).contains(&p.y) {
                Some(3)
            } else if (p.y - r.top()).abs() < 8. && (r.left()..=r.right()).contains(&p.x) {
                Some(1)
            } else if (p.y - r.bottom()).abs() < 8. && (r.left()..=r.right()).contains(&p.x) {
                Some(5)
            } else {
                r.contains(p).then_some(8)
            }
        })
}
pub(super) fn fit_aspect(c: [f32; 4], ratio: f32) -> [f32; 4] {
    let width = c[2].min(c[3] * ratio);
    let height = width / ratio;
    [
        c[0] + (c[2] - width) * 0.5,
        c[1] + (c[3] - height) * 0.5,
        width,
        height,
    ]
}
pub(super) fn resize_crop(
    c: [f32; 4],
    delta: [f32; 2],
    handle: usize,
    ratio: Option<f32>,
) -> [f32; 4] {
    if handle == 8 {
        return [
            (c[0] + delta[0]).clamp(0., (1. - c[2]).max(0.)),
            (c[1] + delta[1]).clamp(0., (1. - c[3]).max(0.)),
            c[2],
            c[3],
        ];
    }
    let left = matches!(handle, 0 | 6 | 7);
    let right = matches!(handle, 2..=4);
    let top = matches!(handle, 0..=2);
    let bottom = matches!(handle, 4..=6);
    let mut x0 = c[0];
    let mut y0 = c[1];
    let mut x1 = c[0] + c[2];
    let mut y1 = c[1] + c[3];
    let min_width = c[2].min(1e-4);
    let min_height = c[3].min(1e-4);
    if left {
        x0 = (x0 + delta[0]).clamp(0., (x1 - min_width).max(0.));
    }
    if right {
        x1 = (x1 + delta[0]).clamp((x0 + min_width).min(1.), 1.);
    }
    if top {
        y0 = (y0 + delta[1]).clamp(0., (y1 - min_height).max(0.));
    }
    if bottom {
        y1 = (y1 + delta[1]).clamp((y0 + min_height).min(1.), 1.);
    }
    if let Some(r) = ratio {
        let corner = (left || right) && (top || bottom);
        let mut width = x1 - x0;
        let mut height = y1 - y0;
        if corner {
            let anchor = [
                if left { c[0] + c[2] } else { c[0] },
                if top { c[1] + c[3] } else { c[1] },
            ];
            width = width
                .max(height * r)
                .min(if left { anchor[0] } else { 1. - anchor[0] })
                .min((if top { anchor[1] } else { 1. - anchor[1] }) * r);
            height = width / r;
            x0 = if left { anchor[0] - width } else { anchor[0] };
            y0 = if top { anchor[1] - height } else { anchor[1] };
        } else if left || right {
            let center = c[1] + c[3] * 0.5;
            width = width.min(2. * center.min(1. - center) * r);
            height = width / r;
            x0 = if left { c[0] + c[2] - width } else { c[0] };
            y0 = center - height * 0.5;
        } else {
            let center = c[0] + c[2] * 0.5;
            height = height.min(2. * center.min(1. - center) / r);
            width = height * r;
            x0 = center - width * 0.5;
            y0 = if top { c[1] + c[3] - height } else { c[1] };
        }
        return [x0.max(0.), y0.max(0.), width, height];
    }
    [x0.max(0.), y0.max(0.), x1 - x0, y1 - y0]
}
fn draw_grid(painter: egui::Painter, rect: Rect, grid: Grid, fine: bool, points_per_pixel: f32) {
    let visible = rect.intersect(painter.clip_rect());
    if !visible.is_positive() {
        return;
    }
    let stroke = egui::Stroke::new(1., Color32::from_white_alpha(110));
    let fractions: &[f32] = match grid {
        Grid::None | Grid::Diagonals => &[],
        Grid::Thirds => &[1. / 3., 2. / 3.],
        Grid::Golden => &[0.381966, 0.618034],
        Grid::Center => &[0.5],
        Grid::Architecture => &[1. / 6., 2. / 6., 0.5, 4. / 6., 5. / 6.],
    };
    // Halving the pitch adds lines between existing ones. Stop at one output pixel.
    let mut pitch = points_per_pixel;
    if fine && pitch.is_finite() && pitch > 0. {
        while pitch < 12. {
            pitch *= 2.;
        }
        let minor = egui::Stroke::new(1., Color32::from_white_alpha(55));
        for axis in 0..2 {
            let origin = rect.min[axis];
            let length = rect.size()[axis];
            let first = ((visible.min[axis] - origin) / pitch).ceil() as i64;
            let last = ((visible.max[axis] - origin) / pitch).floor() as i64;
            for index in first.max(1)..=last {
                let offset = index as f32 * pitch;
                if offset >= length || fractions.iter().any(|t| (t * length - offset).abs() < 1.) {
                    continue;
                }
                if axis == 0 {
                    painter.vline(origin + offset, visible.y_range(), minor);
                } else {
                    painter.hline(visible.x_range(), origin + offset, minor);
                }
            }
        }
    }
    for &t in fractions {
        painter.vline(rect.left() + t * rect.width(), visible.y_range(), stroke);
        painter.hline(visible.x_range(), rect.top() + t * rect.height(), stroke);
    }
    if grid == Grid::Diagonals {
        painter.line_segment([rect.left_top(), rect.right_bottom()], stroke);
        painter.line_segment([rect.right_top(), rect.left_bottom()], stroke);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panoramic_presets_fit_and_restore_both_orientations() {
        let (width, height) = (6000, 4000);
        for (label, expected) in [("2:1 · Univisium", 2.), ("65:24 · XPan", 65. / 24.)] {
            let preset = Aspect::choices().find(|p| p.label() == label).unwrap();
            assert_eq!(preset.ratio(width, height), Some(expected));
            for portrait in [false, true] {
                let ratio = if portrait { expected.recip() } else { expected };
                let mut framing = Framing::default();
                framing.sync_aspect(Some(ratio), width, height);
                assert_eq!(framing.aspect, preset);
                assert_eq!(framing.portrait, portrait);
                let crop = fit_aspect([0., 0., 1., 1.], ratio * height as f32 / width as f32);
                assert!((width as f32 * crop[2] / (height as f32 * crop[3]) - ratio).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn fine_grid_subdivides_in_image_pixels_and_only_paints_visible_minor_lines() {
        let ctx = egui::Context::default();
        let origin = Pos2::new(10., 10.);
        let visible = Rect::from_min_size(origin, Vec2::new(768., 384.));
        let lines = |fine, scale, pan| {
            let crop = Rect::from_min_size(origin - pan, visible.size() * scale);
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_grid(
                    ui.painter().with_clip_rect(visible),
                    crop,
                    Grid::Thirds,
                    fine,
                    scale,
                );
            });
            output.textures_delta.clear();
            let mut main = 0;
            let mut vertical = Vec::new();
            for shape in output.shapes {
                if let egui::Shape::LineSegment { points, stroke } = shape.shape {
                    match stroke.color.a() {
                        110 => main += 1,
                        55 => {
                            assert!(points.iter().all(|p| visible.contains(*p)));
                            if points[0].x == points[1].x {
                                vertical.push((points[0].x - crop.left()) / scale);
                            }
                        }
                        _ => {}
                    }
                }
            }
            (main, vertical)
        };
        assert_eq!(lines(false, 1., Vec2::ZERO), (4, vec![]));
        let (main, fit) = lines(true, 1., Vec2::ZERO);
        assert_eq!(main, 4);
        assert_eq!(fit.len(), 45);
        assert_eq!(&fit[..2], &[16., 32.]);
        assert!(!fit.contains(&256.) && !fit.contains(&512.)); // Thirds draw once.
        let (_, zoomed) = lines(true, 2., Vec2::new(21., 0.));
        assert_eq!(&zoomed[..3], &[16., 24., 32.]); // Still anchored after panning.
        let (_, pixels) = lines(true, 32., Vec2::ZERO);
        assert_eq!(&pixels[..2], &[1., 2.]);
    }
}
