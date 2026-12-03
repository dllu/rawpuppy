use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use rawpuppy::{
    color::OutputSpace,
    edits::{Edits, ReconstructionPreset},
    export,
    input::SensorImage,
    render::{Backend, Renderer},
    sidecar,
};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(version, about = "A minimal, non-destructive RAW photo editor")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Limit workers to share the workstation.
    #[arg(long, global = true, default_value_t = 8)]
    threads: usize,
    /// Photo compute backend. Auto prefers CUDA, then Vulkan/Metal, then CPU.
    #[arg(long, global = true, value_enum, default_value = "auto")]
    backend: Backend,
}
#[derive(Subcommand)]
enum Command {
    /// Open the native single-photo editor.
    Edit {
        input: Option<PathBuf>,
        #[arg(long)]
        display_profile: Option<PathBuf>,
        /// Prefer native extended-linear HDR presentation, with SDR fallback.
        #[arg(long)]
        hdr: bool,
    },
    /// Install or update the Bayer RAW runtime for this user (requires uv).
    #[command(disable_help_flag = true)]
    SetupReconstruction {
        /// Options passed to the reconstruction installer, including --help.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        options: Vec<std::ffi::OsString>,
    },
    /// Decode and inspect camera calibration and dimensions.
    Inspect { input: PathBuf },
    /// Fit architectural perspective from a lens-corrected preview; abstain on weak evidence.
    Perspective {
        input: PathBuf,
        #[arg(long, value_enum, default_value = "vertical")]
        mode: rawpuppy::perspective::Mode,
        #[arg(long, value_enum, default_value = "auto")]
        mask_provider: rawpuppy::perspective::MaskProvider,
        /// Write the result to this preview/export destination.
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 1440)]
        max_edge: usize,
        #[arg(long)]
        save_edits: bool,
        #[arg(long)]
        overwrite: bool,
    },
    /// Install a locally prepared and verified SAM 3 architecture detector.
    #[cfg(feature = "sam3")]
    InstallSam3 { directory: PathBuf },
    /// Apply the fixed pipeline and export without changing the original.
    Export {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        sidecar: Option<PathBuf>,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        exposure: f32,
        #[arg(long)]
        max_edge: Option<usize>,
        #[arg(long, value_enum, default_value = "srgb")]
        color_space: OutputSpace,
        #[arg(long)]
        overwrite: bool,
        /// AI joint demosaicing and denoising preset. Defaults to the saved edit, or fast.
        #[arg(long, value_enum)]
        reconstruction: Option<ReconstructionPreset>,
        /// Override the camera ISO used for joint reconstruction.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        denoise_iso: Option<u32>,
        /// Blend in the original Bayer luminance (0 to 100 percent).
        #[arg(long)]
        original_luma: Option<f32>,
    },
    /// Print the notices and licenses for the bundled Lensfun library and database.
    LensfunLicenses,
    /// Print a default JSON recipe for scripting.
    Recipe,
    /// Download and verify the recent Moebius scene inpainting checkpoint and VAE.
    FetchMoebius,
    /// Generate non-destructive Moebius layers for painted regions or geometric corners.
    #[cfg(feature = "moebius")]
    Inpaint {
        input: PathBuf,
        output: PathBuf,
        /// Normalized x,y,radius of an area to replace; may be repeated.
        #[arg(long,value_parser=parse_erase)]
        erase: Vec<[f32; 3]>,
        #[arg(long)]
        fill_gaps: bool,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(long, default_value_t = 0)]
        seed: i64,
        #[arg(long)]
        max_edge: Option<usize>,
        #[arg(long)]
        save_edits: bool,
        #[arg(long, value_enum, default_value = "srgb")]
        color_space: OutputSpace,
        #[arg(long)]
        overwrite: bool,
    },
    /// Save a JSON recipe into an output ending in .rawpuppy.xmp.
    Save { recipe: PathBuf, output: PathBuf },
}
fn main() -> Result<()> {
    #[cfg(feature = "cuda")]
    if std::env::var_os("RUST_MIN_STACK").is_none() {
        // SAFETY: this is process startup, before parsing, initializing any runtime,
        // or spawning threads. CubeCL's CUDA compiler needs a larger worker stack.
        unsafe {
            std::env::set_var("RUST_MIN_STACK", "33554432");
        }
    }
    let cli = Cli::parse();
    ensure!(cli.threads > 0, "Thread count must be nonzero");
    rayon::ThreadPoolBuilder::new()
        .num_threads(cli.threads)
        .build_global()?;
    match cli.command.unwrap_or(Command::Edit {
        input: None,
        display_profile: None,
        hdr: false,
    }) {
        Command::Edit {
            input,
            display_profile,
            hdr,
        } => rawpuppy::gui::run(input, display_profile, cli.backend, hdr)?,
        Command::SetupReconstruction { options } => {
            let exe = std::env::current_exe()?;
            let bin = exe
                .parent()
                .context("Cannot locate the application directory")?;
            let resources = if cfg!(target_os = "macos") {
                bin.join("../Resources")
            } else {
                bin.join("resources")
            };
            let installer = resources.join("install_reconstruction.py");
            ensure!(
                installer.is_file(),
                "Cannot find the bundled reconstruction installer. In a source checkout, run python3 tools/install_reconstruction.py"
            );
            let status = std::process::Command::new("uv")
                .args(["run", "--no-project", "--python", "3.12"])
                .arg(installer)
                .args(options)
                .status()
                .context("Starting the reconstruction installer. Install uv and make it available on PATH")?;
            ensure!(
                status.success(),
                "Reconstruction installer exited with {status}"
            );
        }
        Command::LensfunLicenses => print!(
            "{}",
            concat!(
                include_str!("../docs/licenses/lensfun/NOTICE"),
                "\n",
                include_str!("../docs/licenses/lensfun/LICENSE-LGPL-3.0"),
                "\n",
                include_str!("../docs/licenses/lensfun/LICENSE-GPL-3.0"),
                "\n",
                include_str!("../docs/licenses/lensfun/COPYING.CC_BY-SA_3.0"),
            )
        ),
        Command::Inspect { input } => {
            let start = Instant::now();
            let image = std::sync::Arc::new(SensorImage::open(&input)?);
            println!("{}", serde_json::to_string_pretty(&image.metadata)?);
            eprintln!(
                "Decoded in {:.2}s; {:.1} MiB sensor allocation",
                start.elapsed().as_secs_f64(),
                image.data.len() as f64 * 4. / 1048576.
            );
        }
        #[cfg(feature = "sam3")]
        Command::InstallSam3 { directory } => {
            println!("{}", rawpuppy::sam3::install(&directory)?.display())
        }
        Command::Perspective {
            input,
            mode,
            mask_provider,
            output,
            max_edge,
            save_edits,
            overwrite,
        } => {
            ensure!(max_edge > 0, "Maximum edge must be positive");
            if let Some(output) = &output {
                ensure!(
                    output.canonicalize().ok().as_ref() != Some(&input.canonicalize()?),
                    "Perspective export cannot overwrite the original"
                );
            }
            let image = std::sync::Arc::new(SensorImage::open(&input)?);
            let mut edits = sidecar::load_for_default(&input, Edits::for_image(&image))?;
            let mut renderer = Renderer::new(cli.backend);
            renderer.set_document(input.clone());
            let mut report = rawpuppy::perspective::Engine::default().run(
                &mut renderer,
                image.clone(),
                &edits,
                mode,
                mask_provider,
            )?;
            if let Some(geometry) = &mut report.solution {
                rawpuppy::crop::after_perspective(&image, &edits, geometry, None)?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            let geometry = report.solution.ok_or_else(|| {
                anyhow::anyhow!("Automatic perspective declined: {}", report.reason)
            })?;
            edits.geometry = geometry;
            if let Some(output) = output {
                let capture = image.metadata.capture.clone();
                let rendered = renderer.render(image, &edits, Some(max_edge))?;
                export::write_with_metadata(
                    &output,
                    &rendered,
                    OutputSpace::Srgb,
                    overwrite,
                    &capture,
                )?;
            }
            if save_edits {
                sidecar::save(&sidecar::path_for(&input), &edits)?;
            }
        }
        Command::Export {
            input,
            output,
            sidecar: explicit,
            exposure,
            max_edge,
            color_space,
            overwrite,
            denoise_iso,
            original_luma,
            reconstruction,
        } => {
            let original = input.canonicalize()?;
            ensure!(
                output.canonicalize().ok().as_ref() != Some(&original),
                "Export cannot overwrite the original"
            );
            ensure!(max_edge != Some(0), "Maximum edge must be positive");
            let start = Instant::now();
            let image = std::sync::Arc::new(SensorImage::open(&input)?);
            let decoded = start.elapsed();
            let mut edits = if let Some(path) = explicit {
                sidecar::load(&path)?
            } else {
                sidecar::load_for_default(&input, Edits::for_image(&image))?
            };
            edits.scene.exposure += exposure;
            if image.cfa.is_some()
                && let Some(preset) = reconstruction
            {
                edits.raw.reconstruction_preset = preset;
            }
            if let Some(percent) = original_luma {
                ensure!(image.cfa.is_some(), "Original luma requires a Bayer RAW");
                edits.raw.original_luma_percent = percent;
                edits.validate()?;
            }
            if denoise_iso.is_some() {
                edits.raw.denoise_iso = denoise_iso;
            }
            let mut renderer = Renderer::new(cli.backend);
            renderer.set_document(input.clone());
            let capture = image.metadata.capture.clone();
            let rendered = renderer.render(image, &edits, max_edge)?;
            let processed = start.elapsed();
            export::write_with_metadata(&output, &rendered, color_space, overwrite, &capture)?;
            eprintln!("Compute: {}", renderer.label());
            eprintln!(
                "{} × {} → {} · decode {:.2}s · render {:.2}s · export {:.2}s",
                rendered.width,
                rendered.height,
                output.display(),
                decoded.as_secs_f64(),
                (processed - decoded).as_secs_f64(),
                (start.elapsed() - processed).as_secs_f64()
            );
        }
        Command::Recipe => println!("{}", serde_json::to_string_pretty(&Edits::default())?),
        Command::FetchMoebius => println!("{}", rawpuppy::models::fetch_moebius()?.display()),
        #[cfg(feature = "moebius")]
        Command::Inpaint {
            input,
            output,
            erase,
            fill_gaps,
            steps,
            seed,
            max_edge,
            save_edits,
            color_space,
            overwrite,
        } => {
            ensure!(
                !erase.is_empty() || fill_gaps,
                "Supply --erase x,y,radius or --fill-gaps"
            );
            ensure!(max_edge != Some(0), "Maximum edge must be positive");
            ensure!(
                output.canonicalize().ok().as_ref() != Some(&input.canonicalize()?),
                "Inpainting cannot overwrite the original"
            );
            let image = std::sync::Arc::new(SensorImage::open(&input)?);
            let mut edits = sidecar::load_for_default(&input, Edits::for_image(&image))?;
            let mut renderer = Renderer::new(cli.backend);
            renderer.set_document(input.clone());
            let (w, h) = renderer.dimensions(image.clone(), &edits, None)?;
            let dabs: Vec<_> = erase
                .into_iter()
                .map(|p| rawpuppy::synthesis::MaskDab {
                    center: [p[0], p[1]],
                    radius: p[2],
                })
                .collect();
            let mut regions = Vec::new();
            if !dabs.is_empty() {
                regions.push((
                    rawpuppy::synthesis::brush_context(&dabs, w, h)?,
                    dabs,
                    false,
                ));
            }
            if fill_gaps {
                for region in renderer.gap_contexts(image.clone(), &edits)? {
                    regions.push((region, vec![], true));
                }
            }
            ensure!(!regions.is_empty(), "No geometric gaps to fill");
            let settings = rawpuppy::moebius::Sampling {
                steps,
                seed,
                ..Default::default()
            };
            settings.validate()?;
            let start = Instant::now();
            for (region, dabs, gaps) in regions {
                if let Some(fill) =
                    renderer.generate_fill(image.clone(), &edits, region, dabs, gaps, &settings)?
                {
                    edits.display.synthesis.push(fill);
                }
            }
            let capture = image.metadata.capture.clone();
            let rendered = renderer.render(image, &edits, max_edge)?;
            export::write_with_metadata(&output, &rendered, color_space, overwrite, &capture)?;
            if save_edits {
                sidecar::save(&sidecar::path_for(&input), &edits)?;
            }
            eprintln!(
                "Generated {} saved layers in {:.2}s → {}",
                edits.display.synthesis.len(),
                start.elapsed().as_secs_f64(),
                output.display()
            );
        }
        Command::Save { recipe, output } => {
            ensure!(
                output
                    .file_name()
                    .is_some_and(|name| name.as_encoded_bytes().ends_with(b".rawpuppy.xmp")),
                "Edit sidecars must use the .rawpuppy.xmp suffix"
            );
            let edits: Edits = serde_json::from_slice(&std::fs::read(recipe)?)?;
            sidecar::save(&output, &edits)?;
        }
    }
    Ok(())
}

#[cfg(feature = "moebius")]
fn parse_erase(text: &str) -> std::result::Result<[f32; 3], String> {
    let values: Vec<f32> = text
        .split(',')
        .map(|v| v.parse::<f32>().map_err(|e| e.to_string()))
        .collect::<std::result::Result<_, _>>()?;
    if values.len() != 3 || values.iter().any(|v| !v.is_finite()) || values[2] <= 0. {
        return Err("Use x,y,radius with finite values and a positive radius".into());
    }
    Ok([values[0], values[1], values[2]])
}
