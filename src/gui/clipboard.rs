//! Transfer edit parameters between photographs and running editor instances.
use super::{controls::Section, *};
use anyhow::Context;
use std::{
    collections::BTreeSet, fs, io::ErrorKind, path::Path, thread::JoinHandle, time::Duration,
};

type Modules = BTreeSet<Section>;

const MODULES: [Section; 9] = [
    Section::Sensor,
    Section::Framing,
    Section::Light,
    Section::Color,
    Section::Tone,
    Section::Retouch,
    Section::Curve,
    Section::Split,
    Section::Detail,
];

impl Section {
    fn available_for(self, image: &SensorImage) -> bool {
        !matches!(self, Self::Sensor) || image.raw_integer || image.cfa.is_some()
    }

    fn transfer(self, from: &Edits, to: &mut Edits) {
        match self {
            Self::Sensor => to.raw.clone_from(&from.raw),
            Self::Framing => {
                to.geometry.clone_from(&from.geometry);
                to.lens.clone_from(&from.lens);
            }
            Self::Light => {
                to.scene.exposure = from.scene.exposure;
                to.scene.vignette = from.scene.vignette;
                to.scene.graduated.clone_from(&from.scene.graduated);
            }
            Self::Color => {
                to.scene.illuminant = from.scene.illuminant;
                to.scene.calibration = from.scene.calibration;
                to.scene.mixer = from.scene.mixer;
            }
            Self::Tone => to.tone.clone_from(&from.tone),
            Self::Retouch => to.display.retouch.clone_from(&from.display.retouch),
            Self::Curve => to.display.curve.clone_from(&from.display.curve),
            Self::Split => {
                to.display.shadows = from.display.shadows;
                to.display.highlights = from.display.highlights;
                to.display.split_strength = from.display.split_strength;
            }
            Self::Detail => to.detail.clone_from(&from.detail),
            Self::Ai | Self::Output => {}
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CopiedEdits {
    source_name: String,
    modules: Modules,
    edits: Edits,
}

impl CopiedEdits {
    fn capture(source_name: String, edits: &Edits, modules: Modules) -> Self {
        // Start with a clean recipe so an omitted module or photo-bound asset never leaves the photo.
        let mut snapshot = Edits::default();
        for module in &modules {
            module.transfer(edits, &mut snapshot);
        }
        Self {
            source_name,
            modules,
            edits: snapshot,
        }
    }

    fn write(&self, path: &Path) -> Result<()> {
        self.edits.validate()?;
        fs::create_dir_all(path.parent().context("Missing edit clipboard directory")?)?;
        sidecar::write_property(path, "CopiedEdits", self)
    }

    fn read(path: &Path) -> Result<Option<Self>> {
        let xml = match fs::read_to_string(path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            read => read.with_context(|| format!("Reading {}", path.display()))?,
        };
        let packet: Self = sidecar::read_property(&xml, "CopiedEdits")?;
        ensure!(
            !packet.modules.is_empty(),
            "The edit clipboard contains no modules"
        );
        packet.edits.validate()?;
        Ok(Some(packet))
    }
}

enum Action {
    Copy,
    Paste(Box<CopiedEdits>),
}

pub(super) struct Picker {
    action: Action,
    available: Modules,
    selected: Modules,
}

enum Outcome {
    Copied,
    Read {
        packet: Option<Box<CopiedEdits>>,
        load: u64,
        revision: u64,
        choose: bool,
    },
}

pub(super) struct EditClipboard {
    path: Option<PathBuf>,
    pending: Option<JoinHandle<Result<Outcome>>>,
    pub(super) picker: Option<Picker>,
}

impl Default for EditClipboard {
    fn default() -> Self {
        Self {
            path: dirs::cache_dir().map(|dir| dir.join("rawpuppy/copied-edits.xmp")),
            pending: None,
            picker: None,
        }
    }
}

impl Drop for EditClipboard {
    fn drop(&mut self) {
        // A copy followed immediately by closing the last window must finish publishing its snapshot.
        if let Some(job) = self.pending.take() {
            let _ = job.join();
        }
    }
}

impl Editor {
    fn transfer_ready(&self) -> bool {
        self.image.is_some()
            && self.busy.is_none()
            && !self.compare
            && self.pending.is_none()
            && !self.dialog_open
    }

    fn clipboard_job(
        &mut self,
        ctx: &egui::Context,
        job: impl FnOnce(&Path) -> Result<Outcome> + Send + 'static,
    ) {
        let Some(path) = self.clipboard.path.clone() else {
            self.error = Some("Could not locate the edit clipboard cache directory".into());
            return;
        };
        match std::thread::Builder::new()
            .name("edit-clipboard".into())
            .spawn(move || job(&path))
        {
            Ok(job) => {
                self.clipboard.pending = Some(job);
                ctx.request_repaint();
            }
            Err(error) => self.error = Some(format!("Opening edit clipboard: {error}")),
        }
    }

    pub(super) fn poll_edit_clipboard(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.clipboard.pending else {
            return;
        };
        if !job.is_finished() {
            ctx.request_repaint_after(Duration::from_millis(16));
            return;
        }
        let result = self
            .clipboard
            .pending
            .take()
            .unwrap()
            .join()
            .unwrap_or_else(|_| Err(anyhow::anyhow!("Edit clipboard worker stopped")));
        match result {
            Err(error) => self.error = Some(format!("Edit clipboard: {error:#}")),
            Ok(Outcome::Copied) => self.status = "Edits copied".into(),
            Ok(Outcome::Read {
                packet,
                load,
                revision,
                choose,
            }) => {
                if load != self.load_generation || !self.transfer_ready() {
                    return;
                }
                if revision != self.history.revision() {
                    self.status = "Paste cancelled because the photo was edited".into();
                    return;
                }
                if let Some(packet) = packet {
                    self.select_or_transfer(ctx, Action::Paste(packet), choose);
                } else {
                    self.status = "Copy edits from a photograph first".into();
                }
            }
        }
    }

    fn select_or_transfer(&mut self, ctx: &egui::Context, action: Action, choose: bool) {
        let Some(image) = &self.image else { return };
        let available: Modules = MODULES
            .into_iter()
            .filter(|module| {
                module.available_for(image)
                    && match &action {
                        Action::Copy => true,
                        Action::Paste(packet) => packet.modules.contains(module),
                    }
            })
            .collect();
        if available.is_empty() {
            self.status = "None of the copied modules apply to this photograph".into();
        } else if choose {
            self.clipboard.picker = Some(Picker {
                selected: available.clone(),
                available,
                action,
            });
        } else {
            self.transfer_modules(ctx, action, available);
        }
    }

    fn transfer_modules(&mut self, ctx: &egui::Context, action: Action, modules: Modules) {
        if let Action::Paste(packet) = action {
            self.paste_modules(&packet, &modules);
            return;
        }
        let name = self
            .path
            .as_deref()
            .and_then(Path::file_name)
            .unwrap_or_default();
        let packet =
            CopiedEdits::capture(name.to_string_lossy().into_owned(), &self.edits, modules);
        self.clipboard_job(ctx, move |path| {
            packet.write(path)?;
            Ok(Outcome::Copied)
        });
    }

    fn read_for_paste(&mut self, ctx: &egui::Context, choose: bool) {
        self.finish_edit_gesture();
        let load = self.load_generation;
        let revision = self.history.revision();
        self.clipboard_job(ctx, move |path| {
            Ok(Outcome::Read {
                packet: CopiedEdits::read(path)?.map(Box::new),
                load,
                revision,
                choose,
            })
        });
    }

    fn paste_modules(&mut self, packet: &CopiedEdits, selected: &Modules) {
        let Some(image) = &self.image else { return };
        let mut next = self.edits.clone();
        for module in packet.modules.intersection(selected) {
            module.transfer(&packet.edits, &mut next);
        }
        // Cross-camera transfers can request an illuminant or embedded lens table
        // that this image cannot render. Keep its working settings in those cases.
        let mut preserved = Vec::new();
        let m = &image.metadata;
        if next.lens != self.edits.lens
            && crate::lens::Correction::compile(
                m.lens_profile.as_ref(),
                &next.lens,
                m.width,
                m.height,
            )
            .is_err()
        {
            next.lens.clone_from(&self.edits.lens);
            preserved.push("lens profile");
        }
        if next.scene.illuminant != self.edits.scene.illuminant
            && crate::calibration::matrix(m, &next.scene).is_err()
        {
            next.scene.illuminant = self.edits.scene.illuminant;
            preserved.push("illuminant");
        }
        if next != self.edits {
            self.finish_edit_gesture();
            if next.geometry != self.edits.geometry {
                self.framing.cancel_drag();
                self.framing.selected = None;
                self.perspective_status = None;
            }
            if next.scene.illuminant != self.edits.scene.illuminant {
                self.calibration_status = None;
            }
            let previous = std::mem::replace(&mut self.edits, next);
            self.sync_framing_aspect();
            self.remember(previous);
            self.status = format!("Pasted edits from {}", packet.source_name);
        } else {
            self.status = "No changes to apply".into();
        }
        if !preserved.is_empty() {
            self.status
                .push_str(&format!(" · kept this photo’s {}", preserved.join(" and ")));
        }
    }

    pub(super) fn edit_clipboard_buttons(&mut self, ui: &mut egui::Ui) {
        let ready = self.transfer_ready() && self.clipboard.pending.is_none();
        ui.add_enabled_ui(ready, |ui| {
            ui.horizontal_wrapped(|ui| {
                if let Some(choose) = split_button(
                    ui,
                    "Copy edits",
                    "Copy settings, including crop and retouch. Generated fills stay with this photo.",
                    "Choose modules to copy",
                ) {
                    self.select_or_transfer(ui.ctx(), Action::Copy, choose);
                }
                if let Some(choose) = split_button(
                    ui,
                    "Paste edits",
                    "Apply all copied modules",
                    "Choose modules to paste",
                ) {
                    self.read_for_paste(ui.ctx(), choose);
                }
            });
        });
    }

    pub(super) fn edit_clipboard_picker(&mut self, ctx: &egui::Context) {
        if !self.transfer_ready() {
            self.clipboard.picker = None;
            return;
        }
        let Some(picker) = self.clipboard.picker.as_mut() else {
            return;
        };
        let (title, verb) = match picker.action {
            Action::Copy => ("Copy selected edits", "Copy"),
            Action::Paste(_) => ("Paste selected edits", "Paste"),
        };
        let response = egui::Modal::new(egui::Id::new("edit module selection")).show(ctx, |ui| {
            ui.set_max_width(360.);
            ui.heading(title);
            if let Action::Paste(packet) = &picker.action {
                ui.add(egui::Label::new(format!("From {}", packet.source_name)).truncate())
                    .on_hover_text(&packet.source_name);
            }
            ui.horizontal(|ui| {
                if ui.button("All").clicked() {
                    picker.selected.clone_from(&picker.available);
                }
                if ui.button("None").clicked() {
                    picker.selected.clear();
                }
            });
            let max_height = ctx.content_rect().height() * 0.55;
            egui::ScrollArea::vertical()
                .max_height(max_height)
                .show(ui, |ui| {
                    for &module in &picker.available {
                        let mut checked = picker.selected.contains(&module);
                        if ui.checkbox(&mut checked, module.label()).changed() {
                            if checked {
                                picker.selected.insert(module);
                            } else {
                                picker.selected.remove(&module);
                            }
                        }
                    }
                });
            ui.separator();
            ui.horizontal(|ui| {
                let apply = ui
                    .add_enabled(!picker.selected.is_empty(), egui::Button::new(verb))
                    .clicked();
                if ui.button("Cancel").clicked() {
                    ui.close();
                }
                apply
            })
            .inner
        });
        if response.inner {
            let picker = self.clipboard.picker.take().unwrap();
            self.transfer_modules(ctx, picker.action, picker.selected);
        } else if response.should_close() {
            self.clipboard.picker = None;
        }
    }
}

/// A click on the label acts immediately; the adjacent arrow opens module selection.
fn split_button(ui: &mut egui::Ui, label: &str, all_hint: &str, select_hint: &str) -> Option<bool> {
    let label = egui::WidgetText::from(label).into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Button,
    );
    let height = ui.spacing().interact_size.y;
    let width = label.size().x + 2. * ui.spacing().button_padding.x + 1. + height;
    ui.allocate_ui_with_layout(
        Vec2::new(width, height),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 1.;
            let left = egui::CornerRadius {
                ne: 0,
                se: 0,
                ..egui::CornerRadius::same(CONTROL_RADIUS)
            };
            let right = egui::CornerRadius {
                nw: 0,
                sw: 0,
                ..egui::CornerRadius::same(CONTROL_RADIUS)
            };
            let all = ui
                .add(egui::Button::new(label).corner_radius(left))
                .on_hover_text(all_hint);
            let arrow = ui
                .add(
                    egui::Button::new("")
                        .min_size(Vec2::splat(height))
                        .corner_radius(right),
                )
                .on_hover_text(select_hint);
            arrow.widget_info(|| {
                egui::WidgetInfo::labeled(egui::WidgetType::Button, arrow.enabled(), select_hint)
            });
            let icon = Rect::from_center_size(arrow.rect.center(), Vec2::new(10., 6.));
            ui.painter().add(egui::Shape::convex_polygon(
                vec![icon.left_top(), icon.right_top(), icon.center_bottom()],
                ui.style().interact(&arrow).fg_stroke.color,
                egui::Stroke::NONE,
            ));
            (all.clicked() || arrow.clicked()).then_some(arrow.clicked())
        },
    )
    .inner
}

#[cfg(test)]
#[path = "tests/clipboard.rs"]
mod tests;
