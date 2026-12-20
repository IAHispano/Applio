use super::*;
use std::collections::{BTreeMap, HashSet};
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

#[derive(Serialize, Deserialize)]
pub struct Entry {
    pub sha256: String,
    pub mode: String,
}
#[derive(Serialize, Deserialize)]
pub struct Manifest {
    schema: u32,
    pub version: String,
    python: [u8; 2],
    pub requirements: Vec<String>,
    #[serde(default)]
    migrations: Vec<Value>,
    #[serde(default)]
    pub files: BTreeMap<String, Entry>,
}

const BOOTSTRAP: [&str; 2] = ["run-updater.bat", "bin/applio-update.exe"];
const REQUIRED: [&str; 6] = [
    "app.py",
    "frontend/app.py",
    "frontend/applio_engine/__init__.py",
    "bin/applio.exe",
    "run-applio.bat",
    TEMPLATE,
];

pub fn safe(name: &str) -> Result<()> {
    for s in name.split('/') {
        let base = s.split('.').next().unwrap().trim_end().to_ascii_lowercase();
        let device = base
            .strip_prefix("com")
            .or_else(|| base.strip_prefix("lpt"));
        ensure!(
            !s.is_empty()
                && !s.ends_with(['.', ' '])
                && !s.contains(['\\', ':', '?', '*', '"', '<', '>', '|'])
                && !s.chars().any(char::is_control)
                && !matches!(
                    base.as_str(),
                    "con" | "aux" | "prn" | "nul" | "conin$" | "conout$"
                )
                && !device
                    .is_some_and(|d| d.chars().count() == 1 && d.chars().all(char::is_numeric)),
            "unsafe package path {name}"
        );
    }
    Ok(())
}
pub fn mode(name: &str) -> Option<&'static str> {
    if safe(name).is_err() {
        return None;
    }
    let ext = Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if name
        .to_ascii_lowercase()
        .starts_with("frontend/tabs/plugins/installed/")
        || name.contains("/__pycache__/")
    {
        return None;
    }
    if name.starts_with("assets/presets/") || name.starts_with("assets/formant_shift/") {
        return (ext == "json").then_some("seed");
    }
    let code = match name {
        "LICENSE"
        | "README.md"
        | "TERMS_OF_USE.md"
        | "app.py"
        | "core.py"
        | "run-applio.bat"
        | "run-applio.sh"
        | "run-updater.bat"
        | "requirements.txt"
        | "requirements-engine.txt"
        | "bin/applio.exe"
        | "bin/applio-update.exe"
        | "assets/version_checker.py"
        | "assets/config_template.json"
        | "assets/tts_voices.json"
        | "assets/update_policy.json"
        | "assets/ecosystem.json"
        | "assets/applio-logo.svg"
        | "assets/ICON.ico" => true,
        _ if name.starts_with("assets/scripts/") => matches!(ext, "bat" | "sh"),
        _ if name.starts_with("frontend/") && !name.starts_with("frontend/tests/") => matches!(
            ext,
            "py" | "css" | "js" | "json" | "html" | "svg" | "woff2" | "ttf" | "md"
        ),
        _ if name.starts_with("assets/fixtures/") => matches!(ext, "wav" | "npy"),
        _ => false,
    };
    code.then_some("replace")
}
impl Manifest {
    fn validate(&self) -> Result<()> {
        version(&self.version)?;
        ensure!(
            self.schema == 1 && self.python == [3, 12] && self.migrations.is_empty(),
            "incompatible update policy, use a full installation"
        );
        let mut seen = HashSet::new();
        for (name, file) in &self.files {
            ensure!(
                mode(name) == Some(file.mode.as_str()),
                "protected file {name}"
            );
            ensure!(
                seen.insert(name.to_lowercase())
                    && file.sha256.len() == 64
                    && file.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
                "duplicate or invalid entry {name}"
            );
        }
        for name in &seen {
            for (i, _) in name.match_indices('/') {
                ensure!(!seen.contains(&name[..i]), "ambiguous file {name}");
            }
        }
        for name in REQUIRED.into_iter().chain(BOOTSTRAP) {
            ensure!(
                self.files.contains_key(name),
                "incomplete update, missing {name}"
            );
        }
        ensure!(
            !self.requirements.is_empty()
                && self
                    .requirements
                    .iter()
                    .all(|n| n.starts_with("requirements") && self.files.contains_key(n)),
            "invalid dependency list"
        );
        Ok(())
    }
}

fn add(zip: &mut ZipWriter<File>, name: &str, file: &Path) -> Result<()> {
    zip.start_file(name, SimpleFileOptions::default())?;
    io::copy(&mut File::open(file)?, zip)?;
    Ok(())
}

pub fn build(root: &Path, out: &Path, seed: bool) -> Result<()> {
    let mut policy: Value = read(&root.join("assets/update_policy.json"))?;
    policy["version"] = json!(installed(root)?);
    let mut manifest: Manifest = serde_json::from_value(policy)?;
    let listing = Command::new("git")
        .current_dir(root)
        .args(["ls-files", "-z"])
        .output()?;
    ensure!(listing.status.success(), "git ls-files failed");
    for name in std::str::from_utf8(&listing.stdout)?
        .split_terminator('\0')
        .chain(["bin/applio.exe", "bin/applio-update.exe"])
    {
        if let Some(mode) = mode(name) {
            let path = target(root, name)?;
            manifest.files.insert(
                name.into(),
                Entry {
                    mode: mode.into(),
                    sha256: digest(&path)?,
                },
            );
        }
    }
    manifest.validate()?;
    fs::create_dir_all(out)?;
    let name = format!("ApplioUpdate-{}.zip", manifest.version);
    let archive = out.join(&name);
    let mut zip = ZipWriter::new(File::create(&archive)?);
    zip.start_file("update-manifest.json", SimpleFileOptions::default())?;
    serde_json::to_writer_pretty(&mut zip, &manifest)?;
    for name in manifest.files.keys() {
        add(&mut zip, &format!("payload/{name}"), &root.join(name))?;
    }
    zip.finish()?;
    let temp = tempfile::tempdir()?;
    unpack(&archive, temp.path())?;
    fs::write(
        archive.with_added_extension("sha256"),
        format!("{}  {name}\n", digest(&archive)?),
    )?;
    let mut zip = ZipWriter::new(File::create(out.join("ApplioUpdater.zip"))?);
    for name in BOOTSTRAP {
        add(&mut zip, name, &root.join(name))?;
    }
    zip.finish()?;
    if seed {
        save(&target(root, INVENTORY)?, &manifest)?;
    }
    println!(
        "Built {} with {} managed files",
        archive.display(),
        manifest.files.len()
    );
    Ok(())
}

pub fn unpack(archive: &Path, stage: &Path) -> Result<Manifest> {
    ensure!(
        archive.metadata()?.len() <= MAX_DOWNLOAD,
        "update too large"
    );
    let mut zip = ZipArchive::new(File::open(archive)?)?;
    ensure!(zip.len() <= 30000, "too many entries");
    let mut limit = 512 * 1024 * 1024u64;
    let mut entries = HashSet::new();
    for i in 0..zip.len() {
        let f = zip.by_index_raw(i)?;
        limit = limit
            .checked_sub(f.size())
            .context("update exceeds size limit")?;
        safe(f.name())?;
        ensure!(
            f.is_file() && !f.is_symlink() && entries.insert(f.name().to_owned()),
            "unexpected archive entry"
        );
    }
    let m: Manifest =
        serde_json::from_reader(zip.by_name("update-manifest.json")?.take(8 * 1024 * 1024))?;
    m.validate()?;
    ensure!(
        m.files.len() + 1 == entries.len(),
        "unexpected archive contents"
    );
    for (name, meta) in &m.files {
        let mut entry = zip.by_name(&format!("payload/{name}"))?;
        let path = target(stage, name)?;
        fs::create_dir_all(path.parent().unwrap())?;
        let size = entry.size();
        let copied = io::copy(
            &mut entry.by_ref().take(size + 1),
            &mut File::create_new(&path)?,
        )?;
        ensure!(
            copied == size && digest(&path)? == meta.sha256,
            "bad payload for {name}"
        );
    }
    ensure!(
        version(&installed(stage)?)? == version(&m.version)?,
        "template version mismatch"
    );
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paths() {
        for n in [
            "../x",
            "a/..",
            "/a",
            "x.exe:evil",
            "a/NUL.txt",
            "a/COM1",
            "a/b.",
            "a//b",
            "a\\b",
            "lpt²",
        ] {
            assert!(safe(n).is_err(), "{n}");
        }
        for n in [
            "logs/user.pth",
            "models/voice.pt",
            "assets/config.json",
            "frontend/tabs/plugins/installed/user/plugin.py",
            "assets/audios/test.wav",
            ".git/config",
            "env/python.exe",
        ] {
            assert!(mode(n).is_none());
        }
        assert_eq!(mode("assets/presets/custom.json"), Some("seed"));
    }
}
