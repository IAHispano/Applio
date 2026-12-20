//! Release packaging and updates deliberately have no dependency on LibTorch.
mod package;
mod transaction;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    process::Command,
};

const TEMPLATE: &str = "assets/config_template.json";
const INVENTORY: &str = ".applio-update/installed.json";
const MAX_DOWNLOAD: u64 = 256 * 1024 * 1024;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Build release assets from a Git checkout.
    #[arg(long,conflicts_with_all=["check","rollback","guard","package"])]
    output: Option<PathBuf>,
    #[arg(long, requires = "output")]
    seed_install: bool,
    #[arg(long,conflicts_with_all=["check","rollback","package"])]
    guard: bool,
    #[arg(long, conflicts_with = "rollback")]
    check: bool,
    #[arg(long, conflicts_with = "package")]
    rollback: bool,
    #[arg(long)]
    package: Option<PathBuf>,
}
fn target(root: &Path, name: &str) -> Result<PathBuf> {
    package::safe(name)?;
    let mut path = root.to_owned();
    for part in name.split('/') {
        path.push(part);
        match fs::symlink_metadata(&path) {
            Ok(m) => {
                ensure!(!m.is_symlink(), "refusing symbolic link {}", path.display());
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    ensure!(
                        m.file_attributes() & 0x400 == 0,
                        "refusing reparse point {}",
                        path.display()
                    );
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(root.join(name))
}
fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(
        &mut File::open(path).with_context(|| path.display().to_string())?,
        &mut hash,
    )?;
    Ok(format!("{:x}", hash.finalize()))
}
fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| format!("reading {}", path.display()))
}
fn atomic(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let parent = path.parent().context("missing parent")?;
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    write(file.as_file_mut())?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}
fn save(path: &Path, data: &impl Serialize) -> Result<()> {
    atomic(path, |file| Ok(serde_json::to_writer_pretty(file, data)?))
}
fn version(v: &str) -> Result<[u32; 3]> {
    let mut parts = v.strip_prefix('v').unwrap_or(v).split('.');
    let mut nums = [0; 3];
    for n in &mut nums {
        let part = parts.next().context("missing version number")?;
        ensure!(
            part.bytes().all(|b| b.is_ascii_digit()),
            "invalid release version"
        );
        *n = part.parse()?;
    }
    ensure!(parts.next().is_none(), "invalid release version");
    Ok(nums)
}
fn installed(root: &Path) -> Result<String> {
    let cfg: Value = read(&target(root, TEMPLATE)?)?;
    Ok(cfg["version"]
        .as_str()
        .context("missing version")?
        .to_owned())
}
fn fetch(url: &str, out: &Path, limit: u64) -> Result<()> {
    ensure!(
        std::env::var_os("APPLIO_OFFLINE").is_none(),
        "downloads disabled in offline mode"
    );
    let agent = ureq::Agent::config_builder()
        .https_only(true)
        .user_agent("Applio-Updater/1")
        .timeout_global(Some(std::time::Duration::from_secs(180)))
        .build()
        .new_agent();
    println!("Downloading {url}");
    let mut response = agent.get(url).call()?;
    let count = io::copy(
        &mut response.body_mut().as_reader().take(limit + 1),
        &mut File::create(out)?,
    )?;
    ensure!(count <= limit, "oversized download");
    Ok(())
}
fn release(work: &Path) -> Result<String> {
    let path = work.join("latest.json");
    fetch(
        "https://api.github.com/repos/IAHispano/Applio/releases/latest",
        &path,
        2 << 20,
    )?;
    let info: Value = read(&path)?;
    ensure!(
        info["draft"] == false && info["prerelease"] == false,
        "not a stable release"
    );
    let tag = info["tag_name"].as_str().context("missing tag")?;
    version(tag)?;
    Ok(tag.to_string())
}
fn download(tag: &str, work: &Path) -> Result<PathBuf> {
    let name = format!("ApplioUpdate-{}.zip", tag.trim_start_matches('v'));
    let url = format!("https://github.com/IAHispano/Applio/releases/download/{tag}/{name}");
    let checksum = work.join("checksum");
    fetch(&format!("{url}.sha256"), &checksum, 4096)
        .context("update checksum unavailable, retry after packaging finishes")?;
    let sum = fs::read_to_string(checksum)?;
    let expected = sum.split_whitespace().next().context("missing checksum")?;
    ensure!(
        expected.len() == 64 && expected.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid checksum"
    );
    let archive = work.join(name);
    fetch(&url, &archive, MAX_DOWNLOAD)?;
    ensure!(digest(&archive)? == expected, "update checksum mismatch");
    Ok(archive)
}

fn dependencies(root: &Path, stage: &Path, m: &package::Manifest) -> Result<()> {
    let python = target(root, "env/python.exe")?;
    if m.requirements
        .iter()
        .all(|n| digest(&root.join(n)).is_ok_and(|s| s == m.files[n].sha256))
    {
        return Ok(());
    }
    let record = target(root, ".applio-update/dependencies-before.txt")?;
    let mut pip = Command::new(&python);
    pip.args(["-I", "-m", "pip"]);
    ensure!(
        pip.arg("freeze")
            .stdout(File::create(record)?)
            .status()?
            .success(),
        "cannot inventory dependencies"
    );
    let mut install = Command::new(python);
    install.current_dir(stage).args([
        "-I",
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu128",
    ]);
    for name in &m.requirements {
        install.arg("-r").arg(stage.join(name));
    }
    ensure!(
        install.status()?.success(),
        "dependency installation failed. Retry to finish. Previous packages listed in .applio-update/dependencies-before.txt"
    );
    Ok(())
}
#[cfg(windows)]
fn check_closed(root: &Path) -> Result<()> {
    let powershell =
        PathBuf::from(std::env::var_os("SystemRoot").context("missing Windows directory")?)
            .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let script = r#"$ErrorActionPreference='Stop'
    $prefixes=@((Join-Path $env:APPLIO_UPDATE_ROOT 'env\'),(Join-Path $env:APPLIO_UPDATE_ROOT 'bin\'))
    foreach($p in Get-Process) {
        if ($p.Path) { foreach ($dir in $prefixes) {
            if ($p.Path.StartsWith($dir,[StringComparison]::OrdinalIgnoreCase)) {exit 1}
        }}
    }"#;
    let path = std::path::absolute(root)?;
    ensure!(
        Command::new(powershell)
            .env("APPLIO_UPDATE_ROOT", path)
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .status()?
            .success(),
        "close Applio, its workers and TensorBoard before updating"
    );
    Ok(())
}
fn run(args: Args) -> Result<()> {
    let root = std::path::absolute(args.root)?;
    if let Some(out) = args.output {
        return package::build(&root, &out, args.seed_install);
    }
    let lock = target(&root, ".applio-update/update.lock")?;
    fs::create_dir_all(lock.parent().unwrap())?;
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock)?;
    file.try_lock().context("another update is in progress")?;
    #[cfg(windows)]
    if !args.guard && !args.check {
        check_closed(&root)?;
    }
    transaction::recover(&root, args.guard || args.check, args.rollback)?;
    if args.guard || args.rollback {
        return Ok(());
    }
    let current = version(&installed(&root)?)?;
    let work = tempfile::tempdir()?;
    let mut remote = None;
    let archive = if let Some(local) = args.package {
        local
    } else {
        let tag = release(work.path())?;
        if version(&tag)? <= current {
            println!("Applio is up to date.");
            return Ok(());
        }
        if args.check {
            println!("Applio {tag} is available.");
            return Ok(());
        }
        remote = Some(version(&tag)?);
        download(&tag, work.path())?
    };
    let stage = work.path().join("payload");
    let manifest = package::unpack(&archive, &stage)?;
    let next = version(&manifest.version)?;
    ensure!(
        remote.is_none_or(|tag| tag == next) && next > current,
        "expected a newer matching release"
    );
    if args.check {
        println!("Validated update {}", manifest.version);
        return Ok(());
    }
    #[cfg(windows)]
    ensure!(
        Command::new(target(&root, "env/python.exe")?)
            .args([
                "-I",
                "-c",
                "import sys; sys.exit(sys.version_info[:2] != (3,12))"
            ])
            .status()?
            .success(),
        "requires the bundled Python 3.12 environment"
    );
    transaction::apply(&root, &stage, &manifest)?;
    println!(
        "Updated Applio to {}. Start run-applio.bat.",
        manifest.version
    );
    Ok(())
}
fn main() -> Result<()> {
    run(Args::parse())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn install_recover_and_rollback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("Applio 音");
        let stage = dir.path().join("stage");
        for base in [&root, &stage] {
            fs::create_dir_all(base.join("assets/presets"))?;
            fs::write(base.join("requirements.txt"), "same")?;
        }
        let preset = "assets/presets/Music.json";
        fs::write(root.join(preset), "custom")?;
        fs::write(root.join("app.py"), "old")?;
        fs::write(root.join("core.py"), "obsolete")?;
        fs::create_dir_all(root.join("logs"))?;
        fs::write(root.join("logs/test.pth"), "user")?;
        save(
            &root.join(INVENTORY),
            &json!({"files":{"core.py":{"sha256":digest(&root.join("core.py"))?}}}),
        )?;
        let cfg = root.join("assets/config.json");
        save(&cfg, &json!({"theme":{"value":3}}))?;
        save(
            &stage.join(TEMPLATE),
            &json!({"version":"2.0.0","theme":{"value":5,"new":1}}),
        )?;
        fs::write(stage.join(preset), "default")?;
        fs::write(stage.join("app.py"), "new")?;
        let mut files = json!({});
        for name in [TEMPLATE, "app.py", preset, "requirements.txt"] {
            files[name] = json!({"sha256":digest(&stage.join(name))?,"mode":package::mode(name)});
        }
        let manifest = serde_json::from_value(
            json!({"files":files,"schema":1,"version":"2.0.0","python":[3,12],"requirements":["requirements.txt"]}),
        )?;
        transaction::apply(&root, &stage, &manifest)?;
        assert_eq!(fs::read_to_string(root.join("app.py"))?, "new");
        assert!(!root.join("core.py").exists());
        assert_eq!(read::<Value>(&cfg)?["theme"], json!({"value":3,"new":1}));
        assert_eq!(fs::read_to_string(root.join(preset))?, "custom");
        transaction::recover(&root, false, true)?;
        assert_eq!(fs::read_to_string(root.join("app.py"))?, "old");
        assert_eq!(fs::read_to_string(root.join("core.py"))?, "obsolete");
        assert_eq!(read::<Value>(&cfg)?, json!({"theme":{"value":3}}));
        assert_eq!(fs::read_to_string(root.join("logs/test.pth"))?, "user");
        let pending = root.join(".applio-update/backups/pending/journal.json");
        save(
            &pending,
            &json!({"status":"applying","version":"2.0.0","entries":[{"path":"app.py","existed":false}]}),
        )?;
        assert!(transaction::recover(&root, true, false).is_err());
        assert!(root.join("app.py").exists());
        transaction::recover(&root, false, false)?;
        assert!(!root.join("app.py").exists());
        transaction::recover(&root, true, false)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlink_parent_is_rejected() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        std::os::unix::fs::symlink("/tmp", tmp.path().join("frontend"))?;
        assert!(target(tmp.path(), "frontend/app.py").is_err());
        Ok(())
    }
}
