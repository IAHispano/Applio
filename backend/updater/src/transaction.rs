use super::*;
#[derive(Serialize, Deserialize)]
struct Change {
    path: String,
    existed: bool,
}
#[derive(Serialize, Deserialize)]
struct Journal {
    status: String,
    version: String,
    entries: Vec<Change>,
}
const CONFIG: &str = "assets/config.json";
fn copy(src: &Path, dst: &Path) -> Result<()> {
    atomic(dst, |f| {
        io::copy(&mut File::open(src)?, f)?;
        Ok(())
    })
}
fn managed(name: &str) -> bool {
    package::mode(name).is_some()
        || matches!(
            name,
            CONFIG | INVENTORY | "assets/updater.py" | "assets/build_update.py"
        )
}
fn restore(root: &Path, folder: &Path, journal: &mut Journal) -> Result<()> {
    let path = target(folder, "journal.json")?;
    journal.status = "applying".into();
    save(&path, journal)?;
    for item in journal.entries.iter().rev() {
        ensure!(managed(&item.path), "unsafe recovery entry {}", item.path);
        let dst = target(root, &item.path)?;
        if item.existed {
            let src = target(folder, &format!("files/{}", item.path))?;
            copy(&src, &dst)?;
        } else if dst.try_exists()? {
            fs::remove_file(dst)?;
        }
    }
    journal.status = "rolled-back".into();
    save(&path, journal)
}
pub fn recover(root: &Path, check: bool, rollback: bool) -> Result<()> {
    let dir = target(root, ".applio-update/backups")?;
    let mut dirs = Vec::new();
    if dir.try_exists()? {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            dirs.push(target(&dir, name.to_str().context("invalid backup path")?)?);
        }
    }
    dirs.sort();
    for folder in dirs.into_iter().rev() {
        let path = target(&folder, "journal.json")?;
        if !path.try_exists()? {
            continue;
        }
        let mut j: Journal = read(&path)?;
        if j.status == "applying" {
            ensure!(!check, "interrupted update. Run run-updater.bat to recover");
            restore(root, &folder, &mut j)?;
            println!("Recovered interrupted update.");
            if rollback {
                return Ok(());
            }
        } else if j.status == "complete" && rollback {
            restore(root, &folder, &mut j)?;
            println!("Restored application and settings. Python packages are unchanged.");
            return Ok(());
        }
    }
    ensure!(!rollback, "no backup to restore");
    Ok(())
}
fn defaults(current: &mut Value, template: &Value) {
    if let (Some(dst), Some(src)) = (current.as_object_mut(), template.as_object()) {
        for (k, v) in src {
            if let Some(item) = dst.get_mut(k) {
                defaults(item, v)
            } else {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
}
pub fn apply(root: &Path, stage: &Path, m: &package::Manifest) -> Result<()> {
    let inventory = target(root, INVENTORY)?;
    let config = target(root, CONFIG)?;
    let mut paths = Vec::new();
    if inventory.try_exists()? {
        let old: Value = read(&inventory)?;
        for (name, meta) in old["files"]
            .as_object()
            .context("invalid installed inventory")?
        {
            if managed(name)
                && package::mode(name) != Some("seed")
                && !m.files.contains_key(name)
                && !matches!(name.as_str(), CONFIG | INVENTORY)
            {
                let p = target(root, name)?;
                // Never prune a user edit, including on the first native update.
                if p.is_file() && meta["sha256"] == digest(&p)? {
                    paths.push(name.clone());
                }
            }
        }
    }
    for (name, entry) in &m.files {
        let p = target(root, name)?;
        if entry.mode == "seed" && p.try_exists()? {
            continue;
        }
        if p.is_file() && digest(&p)? == entry.sha256 {
            continue;
        }
        paths.push(name.clone());
    }
    if config.try_exists()? {
        let mut prefs: Value = read(&config)?;
        ensure!(prefs.is_object(), "invalid local configuration");
        defaults(&mut prefs, &read(&stage.join(TEMPLATE))?);
        prefs["version"] = json!(m.version);
        save(&stage.join(CONFIG), &prefs)?;
        paths.push(CONFIG.into());
    }
    save(&stage.join(INVENTORY), m)?;
    paths.push(INVENTORY.into());
    // Complete every backup and persist the full recovery plan before
    // touching any application file. An interrupted restore is repeatable.
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%6fZ");
    let folder = target(root, &format!(".applio-update/backups/{stamp}"))?;
    fs::create_dir_all(folder.parent().unwrap())?;
    fs::create_dir(&folder)?;
    let mut journal = Journal {
        status: "applying".into(),
        version: m.version.clone(),
        entries: vec![],
    };
    for name in paths {
        let p = target(root, &name)?;
        let existed = p.try_exists()?;
        if existed {
            ensure!(p.is_file(), "directory blocks update: {name}");
            copy(&p, &target(&folder, &format!("files/{name}"))?)?;
        }
        journal.entries.push(Change {
            path: name,
            existed,
        });
    }
    dependencies(root, stage, m)?;
    let path = folder.join("journal.json");
    save(&path, &journal)?;
    let mut install = || -> Result<()> {
        for item in &journal.entries {
            let src = stage.join(&item.path);
            let dst = target(root, &item.path)?;
            if src.is_file() {
                copy(&src, &dst)?
            } else {
                fs::remove_file(dst)?;
            }
        }
        journal.status = "complete".into();
        save(&path, &journal)
    };
    if let Err(e) = install() {
        restore(root, &folder, &mut journal).with_context(|| {
            format!("update failed ({e}), run updater again to finish recovery")
        })?;
        return Err(e);
    }
    println!("Backup saved to {}", folder.display());
    Ok(())
}
