//! AI joint demosaicing and denoising reconstructs normalized photosites once, before color and geometry.
use crate::edits::ReconstructionPreset;
use crate::input::{BAYER_RECONSTRUCTION_VERSION, SensorImage, pixel_count};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpStream},
    path::Path,
    process::{Command, Stdio},
    time::{Duration, SystemTime},
};

// Keep the original cache location to reuse the compiled device plans on upgrades.
// Each preset's installed profile separately fingerprints its weights and inference code.
const RELEASE: &str = "native-corpus-100k-v1";
const DIGEST_LEN: usize = 32;
const IMAGE_BUDGET: u64 = 12 * 1024 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum Progress {
    Installing,
    Retrying(&'static str),
    Tiles([usize; 2]),
}

impl Progress {
    pub(crate) fn fraction(self) -> Option<f32> {
        match self {
            Self::Tiles([done, total]) if total > 0 => Some(done as f32 / total as f32),
            _ => None,
        }
    }
}

fn setup_command() -> Result<Command> {
    let exe = std::env::current_exe()?;
    let bin = exe
        .parent()
        .context("Cannot locate the application directory")?;
    let checkout = option_env!("RAWPUPPY_DISTRIBUTION_BUILD")
        .is_none()
        .then_some(Path::new(env!("CARGO_MANIFEST_DIR")));
    setup_command_for(bin, checkout)
}

fn setup_command_for(bin: &Path, checkout: Option<&Path>) -> Result<Command> {
    let resources = bin.join(if cfg!(target_os = "macos") {
        "../Resources"
    } else {
        "resources"
    });
    let installer = resources.join("install_reconstruction.py");
    let (installer, uv) = if installer.is_file() {
        (
            installer,
            bin.join(if cfg!(windows) { "uv.exe" } else { "uv" }),
        )
    } else if let Some(root) = checkout {
        let installer = root.join("tools/install_reconstruction.py");
        ensure!(
            installer.is_file(),
            "Cannot find the RAW installer at {}",
            installer.display()
        );
        (installer, "uv".into())
    } else {
        bail!("The RAW installer is missing. Extract or reinstall the complete Rawpuppy package.")
    };
    let mut command = reconstruction_command(&uv);
    command
        .args(["run", "--no-project", "--no-config", "--python", "3.12"])
        .arg(installer)
        .env("RAWPUPPY_UV", uv)
        .env_remove("VIRTUAL_ENV");
    Ok(command)
}

fn setup_lock(install: &Path) -> Result<File> {
    let mut directory = fs::DirBuilder::new();
    directory.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        directory.mode(0o700);
    }
    directory.create(install)?;
    lock_file(&install.join("setup.lock"))
}

pub fn setup_reconstruction(options: &[std::ffi::OsString]) -> Result<()> {
    let mut command = setup_command()?;
    let _lock = setup_lock(&crate::models::cache_dir()?.join("corpus"))?;
    let status = command
        .args(options)
        .status()
        .context("Starting uv for RAW setup (source builds require uv on PATH)")?;
    ensure!(
        status.success(),
        "Reconstruction installer exited with {status}"
    );
    Ok(())
}

fn current_profile(profile: &Path) -> Result<Option<Vec<u8>>> {
    let bytes = match fs::read(profile) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
    // Only the GB10 TensorRT service uses the concurrent inference pool.
    // Upgrade it for stall recovery without re-priming other installations.
    let quality = &manifest["presets"]["quality"];
    let required = if quality["device"] == "NVIDIA GB10" && quality["backend"] == "TensorRT" {
        4
    } else {
        3
    };
    Ok(manifest["worker_protocol"]
        .as_u64()
        .filter(|v| *v >= required)
        .map(|_| bytes))
}

fn installed_profile(root: &Path, progress: &mut impl FnMut(Progress)) -> Result<Vec<u8>> {
    let profile = root.join("profile.json");
    if let Some(bytes) = current_profile(&profile)? {
        return Ok(bytes);
    }
    let mut command = setup_command()?;
    progress(Progress::Installing);
    let install = root.parent().context("Missing runtime directory")?;
    let _lock = setup_lock(install)?;
    if let Some(bytes) = current_profile(&profile)? {
        return Ok(bytes);
    }
    let path = install.join("setup.log");
    eprintln!(
        "Preparing the RAW processing runtime. Setup log: {}",
        path.display()
    );
    let log = File::create(&path)?;
    let status = command
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .status()
        .context("Starting uv for RAW setup (source builds require uv on PATH)")?;
    ensure!(
        status.success(),
        "RAW setup failed. Check your internet connection and see {}. Run rawpuppy setup-reconstruction to retry.",
        path.display()
    );
    current_profile(&profile)?.context("RAW setup installed an incompatible inference worker")
}

#[derive(Serialize)]
struct Parameters<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    ca_seed: Option<&'a crate::lens::CaSeed>,
    #[serde(skip_serializing_if = "ReconstructionPreset::is_fast")]
    preset: ReconstructionPreset,
    sensor: [usize; 2],
    origin: [usize; 2],
    active: [usize; 2],
    colors: [usize; 4],
    iso: u32,
    hot: bool,
    integer: bool,
    wb: [f32; 3],
    matrix: [[f32; 3]; 3],
}

#[derive(Serialize, Deserialize)]
struct Endpoint {
    port: u16,
    token: String,
}

fn connection(endpoint: &Endpoint) -> Result<BufReader<TcpStream>> {
    let mut socket = TcpStream::connect_timeout(
        &(Ipv4Addr::LOCALHOST, endpoint.port).into(),
        Duration::from_secs(2),
    )?;
    socket.set_read_timeout(Some(Duration::from_secs(5)))?;
    writeln!(socket, "{}", endpoint.token)?;
    let mut reader = BufReader::new(socket);
    let mut ready = String::new();
    (&mut reader).take(16).read_line(&mut ready)?;
    ensure!(ready == "ready\n", "Inference service handshake failed");
    reader.get_ref().set_read_timeout(None)?;
    Ok(reader)
}

fn lock_file(path: &Path) -> Result<File> {
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    file.lock()?;
    Ok(file)
}

fn reconstruction_command(program: &Path) -> Command {
    let mut command = Command::new(program);
    if std::env::var_os("LIBTORCH").is_some() || std::env::var_os("LIBTORCH_USE_PYTORCH").is_some()
    {
        // Both setup and inference import Torch from the private reconstruction environment.
        command
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH");
    }
    command
}

fn worker(root: &Path) -> Result<BufReader<TcpStream>> {
    // Elect one launcher even when several editors encounter a cold cache together.
    let _startup = lock_file(&root.join("inference.lock"))?;
    let endpoint_file = root.join("endpoint.json");
    if let Ok(bytes) = fs::read(&endpoint_file)
        && let Ok(endpoint) = serde_json::from_slice(&bytes)
        && let Ok(reader) = connection(&endpoint)
    {
        return Ok(reader);
    }
    let install = root.parent().context("Missing runtime directory")?;
    let python = install.join(if cfg!(windows) {
        "venv/Scripts/python.exe"
    } else {
        "venv/bin/python"
    });
    let log = File::create(root.join("worker.log"))?;
    let mut command = reconstruction_command(&python);
    command
        .current_dir(root)
        .args(["-I", "-m", "rawpuppy_corpus.worker"])
        .arg(root)
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_CACHE", install.join("hub"))
        .env("OPENBLAS_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn().with_context(|| {
        format!(
            "Starting AI reconstruction at {}. Run rawpuppy setup-reconstruction (source builds: python3 tools/install_reconstruction.py) once",
            python.display()
        )
    })?;
    let mut line = String::new();
    BufReader::new(child.stdout.take().context("Missing worker stdout")?)
        .take(1024)
        .read_line(&mut line)?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    let endpoint: Endpoint = serde_json::from_str(&line).with_context(|| {
        format!(
            "AI reconstruction could not start. See {}",
            root.join("worker.log").display()
        )
    })?;
    let mut tmp = tempfile::NamedTempFile::new_in(root)?;
    serde_json::to_writer(&mut tmp, &endpoint)?;
    tmp.persist(endpoint_file)?;
    connection(&endpoint)
}

fn write_bayer(path: &Path, source: &SensorImage, hot: bool) -> Result<()> {
    if !hot {
        fs::write(path, bytemuck::cast_slice(&source.data))?;
        return Ok(());
    }
    // Stage corrected input in bounded strips. Read neighbors across strip
    // boundaries from the original, just as Original Luma and clipping do.
    let mut file = File::create(path)?;
    let w = source.metadata.sensor_width;
    let rows = (4 * 1024 * 1024 / w).clamp(1, source.metadata.sensor_height);
    let mut strip = vec![0.; w * rows];
    for top in (0..source.metadata.sensor_height).step_by(rows) {
        let count = rows.min(source.metadata.sensor_height - top);
        let strip = &mut strip[..count * w];
        strip.par_chunks_mut(w).enumerate().for_each(|(dy, row)| {
            for (x, value) in row.iter_mut().enumerate() {
                *value = source.corrected_bayer(x, top + dy);
            }
        });
        file.write_all(bytemuck::cast_slice(strip))?;
    }
    Ok(())
}

fn infer(
    root: &Path,
    job: &Path,
    parameters: &Parameters<'_>,
    source: &SensorImage,
    hot: bool,
    deferred_input: bool,
    progress: &mut impl FnMut(Progress),
) -> Result<(BufReader<TcpStream>, Option<&'static str>)> {
    let write_input = || write_bayer(&job.join("bayer"), source, hot);
    if !deferred_input {
        write_input()?;
    }
    let mut reader = worker(root)?;
    #[derive(Serialize)]
    struct Request<'a> {
        job: &'a Path,
        deferred_input: bool,
        #[serde(flatten)]
        params: &'a Parameters<'a>,
    }
    serde_json::to_writer(
        reader.get_mut(),
        &Request {
            job,
            deferred_input,
            params: parameters,
        },
    )?;
    reader.get_mut().write_all(b"\n")?;
    let mut line = String::new();
    let mut awaiting_input = deferred_input;
    loop {
        line.clear();
        (&mut reader).take(65536).read_line(&mut line)?;
        let reply: serde_json::Value = serde_json::from_str(&line).with_context(|| {
            format!(
                "AI reconstruction stopped. See {}",
                root.join("worker.log").display()
            )
        })?;
        if reply["stage_input"] == true {
            ensure!(awaiting_input, "Unexpected AI reconstruction input request");
            write_input()?;
            reader.get_mut().write_all(b"staged\n")?;
            awaiting_input = false;
            continue;
        }
        if let Some(retry) = reply["retry_backend"].as_str() {
            let label = match retry {
                "cuda" => "native CUDA",
                "cpu" => "CPU",
                _ => bail!("Invalid reconstruction retry backend"),
            };
            progress(Progress::Retrying(label));
            eprintln!("Invalid reconstruction result. Retrying on {label}");
            continue;
        }
        if let Some(tiles) = reply.get("tiles") {
            progress(Progress::Tiles(serde_json::from_value(tiles.clone())?));
            continue;
        }
        if let Some(error) = reply.get("error") {
            bail!(
                "AI reconstruction inference: {}",
                error.as_str().unwrap_or("Unknown worker error")
            )
        }
        ensure!(!awaiting_input, "Worker did not request the Bayer input");
        let backend = reply["backend"]
            .as_str()
            .context("Invalid AI reconstruction response")?;
        ensure!(
            reply["reconstruction_version"].as_u64() == Some(BAYER_RECONSTRUCTION_VERSION.into()),
            "AI reconstruction worker is out of date. Run rawpuppy setup-reconstruction (source builds: python3 tools/install_reconstruction.py)"
        );
        ensure!(
            reply["preset"].as_str() == Some(parameters.preset.key()),
            "Inference service returned the wrong reconstruction preset"
        );
        eprintln!(
            "AI joint demosaicing and denoising · {} · {backend}",
            parameters.preset
        );
        let recovered = match (reply["recovered"] == true, backend) {
            (false, _) => None,
            (true, "cuda") => Some("cuda"),
            (true, "cpu") => Some("cpu"),
            _ => bail!("Invalid recovered reconstruction backend"),
        };
        return Ok((reader, recovered));
    }
}

fn read_pixels(file: &mut File, count: usize) -> Result<(Vec<f32>, blake3::Hash)> {
    let mut data = Vec::new();
    data.try_reserve_exact(count)?;
    #[cfg(feature = "cuda")]
    crate::gpu::advise_sensor_allocation(data.spare_capacity_mut());
    data.resize(count, 0.);
    file.read_exact(bytemuck::cast_slice_mut(&mut data))?;
    let digest = blake3::Hasher::new()
        .update_rayon(bytemuck::cast_slice(&data))
        .finalize();
    Ok((data, digest))
}

fn cached(path: &Path, count: usize) -> Option<Vec<f32>> {
    let mut file = File::open(path).ok()?;
    if file.metadata().ok()?.len() != (count.checked_mul(4)?.checked_add(DIGEST_LEN)?) as u64 {
        return None;
    }
    let (data, digest) = read_pixels(&mut file, count).ok()?;
    let mut expected = [0; DIGEST_LEN];
    file.read_exact(&mut expected).ok()?;
    if expected != *digest.as_bytes() {
        return None;
    }
    let _ = file.set_modified(SystemTime::now());
    Some(data)
}

fn remove_job(path: &Path) -> std::io::Result<()> {
    // Keep the lease marker if Windows still has a mapping on either payload.
    for name in ["bayer", "rgb"] {
        match fs::remove_file(path.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    fs::remove_dir_all(path)
}

fn sweep_jobs(root: &Path) -> Result<()> {
    let _lock = lock_file(&root.join("jobs.lock"))?;
    for item in fs::read_dir(root)? {
        let item = item?;
        if !item.file_name().to_string_lossy().starts_with("job-") || !item.file_type()?.is_dir() {
            continue;
        }
        let path = item.path();
        let has_payload = path.join("bayer").is_file() || path.join("rgb").is_file();
        // A legacy editor can be between creating its lease and locking it.
        if !has_payload
            && !item
                .metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| t.elapsed().unwrap_or_default() > Duration::from_secs(86400))
        {
            continue;
        }
        match File::options().write(true).open(path.join("live.lock")) {
            Ok(lease) if lease.try_lock().is_ok() => {}
            // An interrupted cleanup can remove the marker before the payload.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            _ => continue,
        }
        let _ = remove_job(&path);
    }
    Ok(())
}

fn with_job<T>(root: &Path, run: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let (job, lease) = {
        let _lock = lock_file(&root.join("jobs.lock"))?;
        let job = tempfile::Builder::new().prefix("job-").tempdir_in(root)?;
        let lease = lock_file(&job.path().join("live.lock"))?;
        (job, lease)
    };
    let result = run(job.path());
    let path = job.keep();
    drop(lease);
    for attempt in 0..4 {
        match remove_job(&path) {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) if attempt < 3 => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => eprintln!(
                "Will retry cleanup of {} on next RAW open: {e}",
                path.display()
            ),
        }
    }
    result
}

fn prune(root: &Path, keep: &Path) -> Result<()> {
    let mut entries = Vec::new();
    let mut total = 0u64;
    for item in fs::read_dir(root)? {
        let item = item?;
        let path = item.path();
        if path.extension().is_none_or(|ext| ext != "rgb") {
            continue;
        }
        let meta = item.metadata()?;
        total = total.saturating_add(meta.len());
        if path != keep {
            entries.push((meta.modified()?, path, meta.len()));
        }
    }
    entries.sort_unstable();
    for (_, path, size) in entries {
        if total <= IMAGE_BUDGET {
            break;
        }
        if fs::remove_file(path).is_ok() {
            total -= size;
        }
    }
    Ok(())
}

pub fn reconstruct(source: &SensorImage, hot: bool, iso: u32) -> Result<SensorImage> {
    reconstruct_with_progress(source, hot, iso, ReconstructionPreset::Fast, None, |_| {})
}
pub(crate) fn reconstruct_with_progress(
    source: &SensorImage,
    hot: bool,
    iso: u32,
    preset: ReconstructionPreset,
    ca_seed: Option<&crate::lens::CaSeed>,
    mut progress: impl FnMut(Progress),
) -> Result<SensorImage> {
    let cfa = source.cfa.as_ref().context("Missing Bayer pattern")?;
    ensure!(
        source.cpp == 1 && cfa.width == 2 && cfa.height == 2,
        "AI reconstruction requires 2×2 Bayer RAW"
    );
    let sensor = [source.metadata.sensor_width, source.metadata.sensor_height];
    let count = pixel_count(sensor[0], sensor[1], 1)?;
    let rgb = pixel_count(sensor[0], sensor[1], 3)?;
    let size = rgb
        .checked_add(if source.raw_integer {
            count.div_ceil(4)
        } else {
            0
        })
        .context("Clipping provenance overflow")?;
    ensure!(
        source.data.len() == count
            && iso > 0
            && (0..2).all(|i| source.active[i] >= 2
                && source.origin[i]
                    .checked_add(source.active[i])
                    .is_some_and(|n| n <= sensor[i])),
        "Invalid sensor dimensions or conditioning ISO"
    );
    let params = Parameters {
        ca_seed,
        preset,
        sensor,
        origin: source.origin,
        active: source.active,
        colors: std::array::from_fn(|i| cfa.color_at(i / 2, i % 2)),
        iso,
        // Installed workers understand the legacy filter. Never apply it again
        // to the already corrected Bayer input.
        hot: false,
        integer: source.raw_integer,
        wb: source.metadata.as_shot,
        matrix: source.metadata.camera_to_working,
    };
    ensure!(
        matches!(
            params.colors,
            [0, 1, 1, 2] | [2, 1, 1, 0] | [1, 0, 2, 1] | [1, 2, 0, 1]
        ),
        "Unsupported Bayer pattern"
    );
    let root = crate::models::cache_dir()?.join("corpus").join(RELEASE);
    if root.is_dir()
        && let Err(e) = sweep_jobs(&root)
    {
        eprintln!("Could not finish clearing abandoned RAW jobs: {e}");
    }
    let profile = installed_profile(&root, &mut progress)?;
    let manifest: serde_json::Value = serde_json::from_slice(&profile)?;
    let profile = &manifest["presets"][preset.key()];
    ensure!(
        profile["reconstruction_version"].as_u64() == Some(BAYER_RECONSTRUCTION_VERSION.into()),
        "Run rawpuppy setup-reconstruction (source builds: python3 tools/install_reconstruction.py) to update AI reconstruction"
    );
    let profile = serde_json::to_vec(profile)?;
    let mut hash = blake3::Hasher::new();
    hash.update(RELEASE.as_bytes())
        .update(&profile)
        .update(&serde_json::to_vec(&params)?);
    if hot {
        hash.update(b"bayer-hot-pixel-repair-v2")
            .update(&source.metadata.iso.unwrap_or(100).to_le_bytes());
    }
    hash.update_rayon(bytemuck::cast_slice(&source.data));
    let key = hash.finalize().to_hex();
    let entry = root.join(format!("{key}.rgb"));
    let load = || {
        cached(&entry, size)
            .or_else(|| cached(&entry.with_extension("cuda.rgb"), size))
            .or_else(|| cached(&entry.with_extension("cpu.rgb"), size))
    };
    let data = if let Some(data) = load() {
        data
    } else {
        // Bound the number of persistent lock files. A collision just queues a
        // different result behind this one. The OS releases locks on client exit.
        let bucket = &key[..3];
        let _key_lock = lock_file(&root.join(format!("key-{bucket}.lock")))?;
        if let Some(data) = load() {
            data
        } else {
            progress(Progress::Tiles([0, 0]));
            with_job(&root, |job| {
                // Closing this socket returns the worker's memory reservation after
                // the editor has allocated and verified the full-resolution RGB.
                let (admission, recovered) = infer(
                    &root,
                    job,
                    &params,
                    source,
                    hot,
                    manifest["deferred_input"] == true,
                    &mut progress,
                )?;
                let result = job.join("rgb");
                let mut file = File::options().read(true).append(true).open(&result)?;
                ensure!(
                    file.metadata()?.len() == (size as u64) * 4,
                    "Incomplete AI reconstruction output"
                );
                let (data, digest) = read_pixels(&mut file, size)?;
                // Older editors may hold inference.lock while waiting in this queue.
                drop(admission);
                file.write_all(digest.as_bytes())?;
                drop(file);
                let _cache_lock = lock_file(&root.join("inference.lock"))?;
                let entry = recovered.map_or_else(
                    || entry.clone(),
                    |backend| entry.with_extension(format!("{backend}.rgb")),
                );
                if entry.exists() {
                    fs::remove_file(&entry)?;
                }
                fs::rename(result, &entry)?;
                let _ = prune(&root, &entry);
                Ok(data)
            })?
        }
    };
    Ok(SensorImage {
        metadata: source.metadata.clone(),
        data,
        cfa: None,
        cpp: 3,
        origin: source.origin,
        active: source.active,
        orientation: source.orientation,
        raw_integer: source.raw_integer,
        clipping_offset: source.raw_integer.then_some(rgb),
        luma_offset: None,
        joint_ca: preset == ReconstructionPreset::DirectCa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_uses_the_checkout_or_the_complete_bundle() {
        let temp = tempfile::tempdir().unwrap();
        let bin = temp.path().join("bin");
        fs::create_dir(&bin).unwrap();
        let checkout = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = setup_command_for(&bin, Some(checkout)).unwrap();
        assert_eq!(source.get_program(), "uv");
        assert_eq!(
            source.get_args().last().unwrap(),
            checkout.join("tools/install_reconstruction.py")
        );
        assert!(setup_command_for(&bin, None).is_err());

        let resources = bin.join(if cfg!(target_os = "macos") {
            "../Resources"
        } else {
            "resources"
        });
        fs::create_dir_all(&resources).unwrap();
        let installer = resources.join("install_reconstruction.py");
        File::create(&installer).unwrap();
        for root in [Some(checkout), None] {
            let bundled = setup_command_for(&bin, root).unwrap();
            assert_eq!(
                bundled.get_program(),
                bin.join(if cfg!(windows) { "uv.exe" } else { "uv" })
            );
            assert_eq!(bundled.get_args().last().unwrap(), installer);
        }
    }

    #[test]
    fn failed_and_abandoned_jobs_release_their_payloads_without_touching_live_jobs() {
        let root = tempfile::tempdir().unwrap();
        let orphan = root.path().join("job-from-previous-run");
        fs::create_dir(&orphan).unwrap();
        File::create(orphan.join("live.lock")).unwrap();
        fs::write(orphan.join("bayer"), b"abandoned").unwrap();
        let mut failed = None;
        let result: Result<()> = with_job(root.path(), |job| {
            failed = Some(job.to_owned());
            fs::write(job.join("rgb"), b"partial")?;
            sweep_jobs(root.path())?;
            assert!(!orphan.exists());
            assert!(job.join("rgb").is_file());
            bail!("inference failed")
        });
        assert!(result.is_err());
        assert!(!failed.unwrap().exists());
    }

    #[test]
    fn older_installations_request_the_bundled_worker_upgrade() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("profile.json");
        fs::write(&path, br#"{"presets":{},"deferred_input":true}"#).unwrap();
        assert!(current_profile(&path).unwrap().is_none());
        fs::write(&path, br#"{"presets":{},"worker_protocol":2}"#).unwrap();
        assert!(current_profile(&path).unwrap().is_none());
        let modern = br#"{"presets":{},"worker_protocol":3}"#;
        fs::write(&path, modern).unwrap();
        assert_eq!(
            current_profile(&path).unwrap().as_deref(),
            Some(modern.as_slice())
        );
        for (protocol, backend, current) in [
            (3, "TensorRT", false),
            (3, "cuda", true),
            (4, "TensorRT", true),
        ] {
            let manifest = serde_json::json!({
                "worker_protocol": protocol,
                "presets": {"quality": {"device": "NVIDIA GB10", "backend": backend}}
            });
            fs::write(&path, manifest.to_string()).unwrap();
            assert_eq!(current_profile(&path).unwrap().is_some(), current);
        }
    }

    #[test]
    fn truncated_or_corrupted_cache_entries_are_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("entry.rgb");
        let samples = [-0.25f32, 0.125, 2.];
        let mut bytes = bytemuck::cast_slice(&samples).to_vec();
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        fs::write(&path, &bytes).unwrap();
        assert_eq!(cached(&path, 3).unwrap(), samples);
        bytes[0] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(cached(&path, 3).is_none());
        fs::write(&path, &bytes[..12]).unwrap();
        assert!(cached(&path, 3).is_none());
    }
}
