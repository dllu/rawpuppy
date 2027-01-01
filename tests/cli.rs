use rawpuppy::{edits::Edits, sidecar};
use std::process::Command;

#[test]
fn cli_automatic_backend_matches_cpu_without_a_backend_flag() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input.png");
    image::RgbImage::from_fn(17, 13, |x, y| {
        image::Rgb([(x * 11) as u8, (y * 17) as u8, 100])
    })
    .save(&input)
    .unwrap();
    let automatic = directory.path().join("automatic.png");
    let fallback = directory.path().join("fallback.png");
    let cpu = directory.path().join("cpu.png");
    for (output, use_cpu, missing_toolkit) in [
        (&automatic, false, false),
        (&fallback, false, true),
        (&cpu, true, false),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rawpuppy"));
        if use_cpu {
            command.args(["--backend", "cpu"]);
        }
        if missing_toolkit {
            command.env("CUDA_PATH", directory.path().join("missing-cuda-toolkit"));
        }
        let result = command
            .arg("export")
            .arg(&input)
            .arg(output)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        if missing_toolkit {
            assert!(!stderr.contains("Compute: cuda"), "{stderr}");
            assert!(!stderr.contains("CUDA initialization panicked"), "{stderr}");
        } else if !use_cpu && std::env::var_os("RAWPUPPY_TEST_CUDA").is_some() {
            assert!(stderr.contains("Compute: cuda"), "{stderr}");
        }
    }
    let expected = image::open(cpu).unwrap().to_rgba16();
    for output in [automatic, fallback] {
        let actual = image::open(output).unwrap().to_rgba16();
        assert_eq!(actual.dimensions(), expected.dimensions());
        assert!(
            actual
                .as_raw()
                .iter()
                .zip(expected.as_raw())
                .all(|(a, b)| a.abs_diff(*b) <= 2)
        );
    }
}

#[test]
fn cli_save_only_writes_its_own_sidecar_suffix() {
    let directory = tempfile::tempdir().unwrap();
    let recipe = directory.path().join("edits.json");
    std::fs::write(&recipe, serde_json::to_vec(&Edits::default()).unwrap()).unwrap();
    for name in ["photo.raf", "photo.raf.xmp", "edits.json"] {
        let output = directory.path().join(name);
        if output != recipe {
            std::fs::write(&output, b"immutable original or foreign sidecar").unwrap();
        }
        let original = std::fs::read(&output).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_rawpuppy"))
            .args(["save"])
            .arg(&recipe)
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            !result.status.success(),
            "Save accepted protected destination {name}"
        );
        assert_eq!(
            std::fs::read(&output).unwrap(),
            original,
            "Save replaced {name}"
        );
    }
    let output = directory.path().join("photo.raf.rawpuppy.xmp");
    let result = Command::new(env!("CARGO_BIN_EXE_rawpuppy"))
        .arg("save")
        .arg(&recipe)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(sidecar::load(&output).unwrap(), Edits::default());
}

#[test]
fn cli_export_rejects_original_paths_and_aliases_even_with_overwrite() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("original.png");
    image::RgbImage::from_pixel(2, 2, image::Rgb([40, 100, 180]))
        .save(&input)
        .unwrap();
    let original = std::fs::read(&input).unwrap();
    let recipe = sidecar::path_for(&input);
    sidecar::save(&recipe, &Edits::default()).unwrap();
    let saved = std::fs::read(&recipe).unwrap();
    let outputs = vec![
        input.clone(),
        directory.path().join(".").join("original.png"),
    ];
    #[cfg(unix)]
    let outputs = {
        let mut outputs = outputs;
        let alias = directory.path().join("alias.tiff");
        std::os::unix::fs::symlink(&input, &alias).unwrap();
        outputs.push(alias);
        outputs
    };
    for output in outputs {
        for overwrite in [false, true] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_rawpuppy"));
            command
                .args(["--backend", "cpu", "export"])
                .arg(&input)
                .arg(&output);
            if overwrite {
                command.arg("--overwrite");
            }
            let result = command.output().unwrap();
            assert!(
                !result.status.success(),
                "Export accepted its original destination"
            );
            assert!(
                String::from_utf8_lossy(&result.stderr).contains("cannot overwrite the original")
            );
            assert_eq!(std::fs::read(&input).unwrap(), original);
            assert_eq!(std::fs::read(&recipe).unwrap(), saved);
        }
    }
    #[cfg(unix)]
    assert!(
        std::fs::symlink_metadata(directory.path().join("alias.tiff"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(target_os = "linux")]
#[test]
fn cli_export_write_failure_does_not_publish_or_replace_files() {
    use std::os::unix::process::CommandExt;
    for extension in ["png", "jpg", "tiff", "exr"] {
        for replace in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let input = directory.path().join("input.png");
            image::RgbImage::from_pixel(2, 2, image::Rgb([40, 100, 180]))
                .save(&input)
                .unwrap();
            let original = std::fs::read(&input).unwrap();
            let output = directory.path().join(format!("output.{extension}"));
            let prior = b"existing export must survive failed replacement";
            if replace {
                std::fs::write(&output, prior).unwrap();
            }
            let filenames = || {
                let mut names: Vec<_> = std::fs::read_dir(directory.path())
                    .unwrap()
                    .map(|e| e.unwrap().file_name())
                    .collect();
                names.sort();
                names
            };
            let before = filenames();
            let mut command = Command::new(env!("CARGO_BIN_EXE_rawpuppy"));
            command
                .args(["--backend", "cpu", "export"])
                .arg(&input)
                .arg(&output)
                .args(["--color-space", "linear-srgb"]);
            if replace {
                command.arg("--overwrite");
            }
            // SAFETY: only async-signal-safe operations run in the owned child
            // before exec; the parent and other processes keep their limits.
            unsafe {
                command.pre_exec(|| {
                    let limit = libc::rlimit {
                        rlim_cur: 64,
                        rlim_max: 64,
                    };
                    if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0
                        || libc::signal(libc::SIGXFSZ, libc::SIG_IGN) == libc::SIG_ERR
                    {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            let result = command.output().unwrap();
            assert!(
                !result.status.success(),
                "{extension} export reported success despite failed writes (replace={replace})"
            );
            assert!(
                String::from_utf8_lossy(&result.stderr).contains("File too large"),
                "Expected file-size write failure, got {}",
                String::from_utf8_lossy(&result.stderr)
            );
            if replace {
                assert_eq!(std::fs::read(&output).unwrap(), prior);
            } else {
                assert!(!output.exists());
            }
            assert_eq!(std::fs::read(input).unwrap(), original);
            assert_eq!(filenames(), before, "Failed export left staging files");
        }
    }
}

#[test]
fn scaled_export_filters_fine_lines_in_linear_light() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("stripes.png");
    let output = dir.path().join("small.png");
    image::RgbImage::from_fn(99, 63, |x, y| {
        let r = if x % 2 == 0 { 255 } else { 0 };
        let g = if y % 2 == 0 { 255 } else { 0 };
        image::Rgb([r, g, 255 - r])
    })
    .save(&input)
    .unwrap();
    let mut edits = Edits::default();
    edits.tone.mapper = rawpuppy::edits::ToneMapper::Linear;
    sidecar::save(&sidecar::path_for(&input), &edits).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_rawpuppy"))
        .args(["--backend", "cpu", "export"])
        .arg(input)
        .arg(&output)
        .args(["--max-edge", "33", "--color-space", "linear-srgb"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let image = image::open(output).unwrap().to_rgba16();
    assert_eq!(image.dimensions(), (33, 21));
    // At a 3:1 reduction, sampling just the centre aliases to alternating
    // fully saturated colors. Check every pixel with a complete footprint.
    for y in 1..20 {
        for x in 1..32 {
            let [r, g, b, a] = image.get_pixel(x, y).0;
            assert_eq!(a, u16::MAX);
            assert!(
                [r, g, b].iter().all(|v| v.abs_diff(32768) <= 2),
                "({x}, {y}) = {r} {g} {b}"
            );
        }
    }
}
