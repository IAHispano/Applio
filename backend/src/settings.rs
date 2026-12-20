//! Resolve runtime assets and per-user settings without depending on the CWD.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Write,
    path::{Component, Path, PathBuf},
};
use tempfile::NamedTempFile;

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}
pub fn root() -> PathBuf {
    env_path("APPLIO_ROOT")
        .or_else(|| {
            for base in [env::current_dir().ok(), env::current_exe().ok()]
                .into_iter()
                .flatten()
            {
                if let Some(p) = base.ancestors().find(|p| {
                    p.join("assets/config_template.json").is_file() && p.join("frontend").is_dir()
                }) {
                    return Some(p.to_owned());
                }
            }
            None
        })
        .unwrap_or_else(|| PathBuf::from("."))
}
pub fn code_root() -> PathBuf {
    env_path("APPLIO_CODE_ROOT").unwrap_or_else(root)
}
pub fn fixtures() -> PathBuf {
    let code = code_root();
    let dir = code.join("assets/fixtures");
    if dir.is_dir() { dir } else { code.join("logs") }
}
pub fn models() -> PathBuf {
    env_path("APPLIO_MODELS_DIR").unwrap_or_else(|| root().join("models"))
}
pub fn config_path() -> PathBuf {
    env_path("APPLIO_CONFIG_FILE").unwrap_or_else(|| {
        env_path("APPLIO_CONFIG_DIR")
            .unwrap_or_else(|| {
                directories::BaseDirs::new()
                    .map(|b| b.config_dir().join("Applio"))
                    .unwrap_or_else(|| root().join("assets"))
            })
            .join("config.json")
    })
}
pub fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?)
        .with_context(|| format!("invalid JSON in {}", path.display()))
}
pub fn read_object(path: &Path) -> Result<Value> {
    if !path.try_exists()? {
        return Ok(json!({}));
    }
    let v = read_json(path)?;
    ensure!(
        v.is_object(),
        "{} must contain a JSON object",
        path.display()
    );
    Ok(v)
}
pub fn parent(path: &Path) -> Result<&Path> {
    let dir = path
        .parent()
        .filter(|s| !s.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    Ok(dir)
}
pub fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let mut tmp = NamedTempFile::new_in(parent(path)?)?;
    tmp.write_all(data)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}
pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    atomic_write(path, &serde_json::to_vec_pretty(value)?)
}
fn merge(dst: &mut Value, src: Value) {
    if let Value::Object(m) = src {
        for (k, v) in m {
            if matches!(k.as_str(), "__proto__" | "constructor" | "prototype") {
                continue;
            }
            if v.is_object() && dst[&k].is_object() {
                merge(&mut dst[&k], v)
            } else {
                dst[&k] = v
            }
        }
    }
}
fn defaults() -> Result<Value> {
    Ok(serde_json::from_str(include_str!(
        "../../assets/config_template.json"
    ))?)
}
pub fn config() -> Result<Value> {
    let path = config_path();
    if path.try_exists()?
        || env_path("APPLIO_CONFIG_FILE").is_some()
        || env_path("APPLIO_CONFIG_DIR").is_some()
    {
        configured(read_object(&path)?)
    } else {
        configured(read_object(&root().join("assets/config.json"))?)
    }
}
fn configured(mut preferences: Value) -> Result<Value> {
    let mut data = defaults()?;
    if let Some(obj) = preferences.as_object_mut() {
        obj.remove("version");
    }
    merge(&mut data, preferences);
    Ok(data)
}
pub fn logs() -> Result<PathBuf> {
    if let Some(path) = env_path("APPLIO_LOGS_DIR") {
        return Ok(std::path::absolute(path)?);
    }
    let cfg = config()?;
    let path = ["logs_move_from", "logs_dir"]
        .into_iter()
        .filter_map(|k| cfg[k].as_str())
        .find(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("logs"));
    Ok(std::path::absolute(path)?)
}
pub fn validate_name(name: &str) -> Result<()> {
    let mut parts = Path::new(name).components();
    ensure!(
        matches!(parts.next(), Some(Component::Normal(_)))
            && parts.next().is_none()
            && !name.trim().is_empty()
            && !name.contains(['/', '\\', '|', '\n', '\r', ':'])
            && name.len() <= 220,
        "invalid model name {name:?}"
    );
    Ok(())
}
pub fn experiment(name: &str) -> Result<PathBuf> {
    validate_name(name)?;
    let dir = logs()?.join(name);
    ensure!(
        !dir.is_symlink(),
        "experiment directory cannot be a symbolic link"
    );
    Ok(dir)
}
pub fn resolve(path: &Path) -> Result<PathBuf> {
    if let Ok(rest) = path.strip_prefix("logs") {
        ensure!(
            rest.components().all(|c| matches!(c, Component::Normal(_))),
            "path escapes the logs folder"
        );
        return Ok(logs()?.join(rest));
    }
    Ok(path.to_owned())
}
pub fn distinct_output(source: &Path, output: &Path) -> Result<()> {
    if output.try_exists()? {
        ensure!(
            source.canonicalize()? != output.canonicalize()?,
            "output would overwrite the input file"
        );
    }
    Ok(())
}
/// Serialize read-modify-write across UI processes. The lock must stay
/// separate from the config inode which atomic_write replaces.
pub(crate) fn preferences(changes: Option<&Value>, initialize: bool) -> Result<Value> {
    let path = config_path();
    if changes.is_some() || initialize {
        let lock = path.with_added_extension("lock");
        parent(&lock)?;
        let file = fs::File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock)?;
        file.lock()?;
        let mut current = read_object(&path)?;
        if let Some(changes) = changes {
            ensure!(changes.is_object(), "expected a settings object");
            merge(&mut current, changes.clone());
            write_json(&path, &current)?;
        } else if !path.try_exists()? {
            write_json(&path, &defaults()?)?;
        }
    }
    Ok(json!({"settings":configured(read_object(&path)?)?}))
}

#[cfg(test)]
mod tests {
    #[test]
    fn confined() {
        for n in ["", "/", "../other", "abc/..", "..", "a\\b", "data|extra"] {
            assert!(super::validate_name(n).is_err())
        }
        assert!(super::validate_name("نموذج_صوت").is_ok())
    }
}
