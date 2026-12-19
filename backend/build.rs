use std::{env, path::PathBuf, process::Command};

fn libtorch_dir() -> PathBuf {
    // torch-sys publishes its selected library directory on Linux and macOS.
    if let Some(dir) = env::var_os("DEP_TCH_LIBTORCH_LIB") {
        return dir.into();
    }
    // MSVC builds do not receive that metadata. Use the same interpreter or
    // standalone LibTorch installation as torch-sys.
    if env::var_os("LIBTORCH_USE_PYTORCH").is_some() {
        let output = Command::new("python")
            .args([
                "-c",
                "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')",
            ])
            .output()
            .expect("run the build with the Python environment activated");
        assert!(
            output.status.success(),
            "could not locate LibTorch in the active environment"
        );
        return PathBuf::from(String::from_utf8(output.stdout).unwrap().trim());
    }
    PathBuf::from(
        env::var_os("LIBTORCH_LIB")
            .or_else(|| env::var_os("LIBTORCH"))
            .expect("missing LibTorch installation"),
    )
    .join("lib")
}

fn main() {
    for name in [
        "APPLIO_PORTABLE",
        "LIBTORCH",
        "LIBTORCH_LIB",
        "LIBTORCH_INCLUDE",
        "LIBTORCH_USE_PYTORCH",
        "VIRTUAL_ENV",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let dir = libtorch_dir();
    println!("cargo:rustc-env=APPLIO_TORCH_LIB={}", dir.display());
    println!("cargo:rerun-if-changed=src/runtime/amp.cpp");
    let include = env::var_os("LIBTORCH_INCLUDE")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.parent().unwrap().to_owned())
        .join("include");
    let mut shim = cc::Build::new();
    shim.cpp(true)
        .file("src/runtime/amp.cpp")
        .include(&include)
        .include(include.join("torch/csrc/api/include"))
        .warnings(false);
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        shim.flag("/std:c++17").flag("/EHsc").flag("/bigobj");
        if dir.join("torch_cuda.dll").exists() {
            // Keep the registration-only CUDA DLL in the import table,
            // matching torch.utils.cpp_extension's MSVC linker flags.
            println!("cargo:rustc-link-arg=/INCLUDE:?warp_size@cuda@at@@YAHXZ");
        }
    } else {
        shim.flag("-std=c++17");
    }
    println!("cargo:rustc-check-cfg=cfg(cuda_graphs)");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=src/runtime/graph.cpp");
    // Portable CPU-built wheels must also load with a CPU-only torch.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && dir.join("libtorch_cuda.so").exists()
        && !dir.join("libtorch_hip.so").exists()
        && env::var_os("APPLIO_PORTABLE").is_none()
    {
        let toolkit = env::var_os("CUDA_HOME")
            .map(PathBuf::from)
            .map(|p| p.join("include"))
            .into_iter()
            .chain(
                dir.ancestors()
                    .nth(2)
                    .map(|p| p.join("triton/backends/nvidia/include")),
            )
            .chain([PathBuf::from("/usr/local/cuda/include")])
            .find(|p| {
                p.join("cuda_runtime_api.h").exists() && p.join("crt/host_defines.h").exists()
            });
        if let Some(headers) = toolkit {
            shim.include(headers).file("src/runtime/graph.cpp");
            println!("cargo:rustc-cfg=cuda_graphs");
            println!("cargo:rustc-link-lib=torch_cuda");
            println!("cargo:rustc-link-lib=c10_cuda");
        }
    }
    shim.compile("applio_amp");
    let portable = env::var_os("APPLIO_PORTABLE").is_some();
    if !portable && env::var_os("CARGO_CFG_UNIX").is_some() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // NVRTC opens its builtins by soname. RUNPATH applies to direct
        // dependencies only, so let nested CUDA loads see the wheel's
        // private library directory as well.
        if !portable && let Some(packages) = dir.ancestors().nth(2) {
            for subdir in ["nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"] {
                let path = packages.join(subdir);
                if path.is_dir() {
                    println!(
                        "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
                        path.display()
                    );
                }
            }
        }
        // CUDA and ROCm register dispatch kernels in library initializers.
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch,--as-needed");
    }
}
