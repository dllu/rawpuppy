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

fn test_inspection(size: [usize; 2], region: [f32; 4]) -> Box<Inspection> {
    let edits = Edits::default();
    let n = size[0] * size[1];
    let source = Arc::new(SensorImage::from_rgb(size[0], size[1], vec![0.5; 3 * n]).unwrap());
    let geometry = crate::geometry::Geometry::for_image(&source, &edits).unwrap();
    Box::new(Inspection::new(
        &source,
        &edits.raw,
        geometry,
        region,
        crate::pipeline::Rendered {
            width: size[0],
            height: size[1],
            pixels: vec![[0.5; 4]; n],
        },
        ViewOptions::default(),
    ))
}
