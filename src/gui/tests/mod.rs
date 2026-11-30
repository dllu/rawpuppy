//! Native widget, worker and document-history integration tests.
use super::*;

mod autosave;
mod brushes;
mod calibration;
mod curves;
mod framing;
#[cfg(feature = "moebius")]
mod generation;
mod history;
mod perspective;
mod responsiveness;
mod usability;
mod viewport;
mod worker;

fn text_rect(output: &egui::FullOutput, matches: impl Fn(&str) -> bool) -> Option<Rect> {
    output.shapes.iter().find_map(|shape| match &shape.shape {
        egui::Shape::Text(text) if matches(text.galley.text()) => {
            Some(Rect::from_min_size(text.pos, text.galley.size()))
        }
        _ => None,
    })
}

fn key(key: egui::Key) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }
}
