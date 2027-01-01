import glob
import os
import sys
from multiprocessing import cpu_count

import faiss
import numpy as np
from sklearn.cluster import MiniBatchKMeans

# Parse command line arguments
exp_dir = str(sys.argv[1])
index_algorithm = str(sys.argv[2])

hsvc_feature_dir = os.path.join(exp_dir, "hsvc_prepared", "features")
hsvc_manifest_path = os.path.join(exp_dir, "hsvc_prepared", "manifest.json")
legacy_feature_dir = os.path.join(exp_dir, "extracted")
legacy_filelist_path = os.path.join(exp_dir, "filelist.txt")
model_name = os.path.basename(exp_dir)

has_hsvc_npz = os.path.isdir(hsvc_feature_dir) and bool(
    glob.glob(os.path.join(hsvc_feature_dir, "**", "*.npz"), recursive=True)
)
has_legacy_npy = os.path.isdir(legacy_feature_dir) and bool(
    glob.glob(os.path.join(legacy_feature_dir, "*.npy"))
)
use_hsvc_npz = has_hsvc_npz
if (
    has_hsvc_npz
    and has_legacy_npy
    and os.path.isfile(hsvc_manifest_path)
    and os.path.isfile(legacy_filelist_path)
):
    try:
        if os.path.getmtime(legacy_filelist_path) > os.path.getmtime(
            hsvc_manifest_path
        ):
            use_hsvc_npz = False
    except OSError:
        pass
feature_dir = hsvc_feature_dir if use_hsvc_npz else legacy_feature_dir

if not os.path.exists(feature_dir):
    print(
        f"Feature to generate index file not found at {feature_dir}. Did you run preprocessing and feature extraction steps?"
    )
    sys.exit(1)

index_filename_added = f"{model_name}.index"
index_filepath_added = os.path.join(exp_dir, index_filename_added)

if os.path.exists(index_filepath_added):
    print(f"Index file '{index_filepath_added}' already exists, skipping generation.")
    print(f"Index file for {model_name} generated successfully.")
else:
    npys = []
    print(f"Generating index for '{model_name}', this may take a while...")
    if use_hsvc_npz:
        npz_files = sorted(
            glob.glob(os.path.join(hsvc_feature_dir, "**", "*.npz"), recursive=True)
        )
        for file_path in npz_files:
            try:
                with np.load(file_path) as d:
                    if "content_q" in d.files:
                        phone = (
                            d["content_q"].astype(np.float32)
                            * d["content_scale"].astype(np.float32)[:, None]
                        )
                    elif "content_50hz" in d.files:
                        phone = d["content_50hz"].astype(np.float32)
                    else:
                        continue
            except Exception as e:
                print(f"Warning: Could not load feature file {file_path}: {e}")
                continue
            if phone.size == 0:
                continue
            if phone.ndim == 1:
                phone = phone.reshape(1, -1)
            npys.append(phone)
    else:
        listdir_res = sorted(os.listdir(feature_dir))
        for name in listdir_res:
            file_path = os.path.join(feature_dir, name)
            if not name.endswith(".npy"):
                continue
            try:
                phone = np.load(file_path)
            except Exception as e:
                print(f"Warning: Could not load feature file {file_path}: {e}")
                continue
            if phone.size == 0:
                continue
            if phone.ndim == 1:
                phone = phone.reshape(1, -1)
            npys.append(phone)

    if not npys:
        print(
            f"Feature files in {feature_dir} could not be loaded correctly. Did you run preprocessing and feature extraction steps?"
        )
        sys.exit(1)

    big_npy = np.concatenate(npys, axis=0).astype(np.float32)

    big_npy_idx = np.arange(big_npy.shape[0])
    np.random.shuffle(big_npy_idx)
    big_npy = big_npy[big_npy_idx]

    n_vectors = int(big_npy.shape[0])
    if n_vectors == 0:
        print(
            f"Feature files in {feature_dir} contained no vectors. Did you run preprocessing and feature extraction steps?"
        )
        sys.exit(1)

    if n_vectors > 2e5 or index_algorithm == "KMeans":
        n_clusters = min(10000, n_vectors)
        if n_clusters < 1:
            print(f"Not enough feature vectors ({n_vectors}) to build an index.")
            sys.exit(1)
        if n_clusters < 10000:
            print(
                f"Small dataset ({n_vectors} vectors): reducing KMeans clusters to {n_clusters}."
            )
        big_npy = (
            MiniBatchKMeans(
                n_clusters=n_clusters,
                verbose=True,
                batch_size=256 * cpu_count(),
                compute_labels=False,
                init="random",
            )
            .fit(big_npy)
            .cluster_centers_.astype(np.float32)
        )
        n_vectors = int(big_npy.shape[0])

    # IVF needs at least ~39 training points per centroid (nlist <= N/39)
    # and nlist >= 1. Tiny datasets fall back to a Flat index instead of
    # crashing inside faiss.index_factory("IVF0,Flat").
    if n_vectors < 39:
        print(
            f"Small dataset ({n_vectors} vectors): using Flat index (no IVF training)."
        )
        index_added = faiss.IndexFlatL2(768)
        index_added.add(big_npy)
    else:
        n_ivf = max(1, min(int(16 * np.sqrt(n_vectors)), n_vectors // 39))

        # index_added
        index_added = faiss.index_factory(768, f"IVF{n_ivf},Flat")
        index_ivf_added = faiss.extract_index_ivf(index_added)
        index_ivf_added.nprobe = 1
        index_added.train(big_npy)

        batch_size_add = 8192
        for i in range(0, big_npy.shape[0], batch_size_add):
            index_added.add(big_npy[i : i + batch_size_add])

    faiss.write_index(index_added, index_filepath_added)
    print(f"Saved index file '{index_filepath_added}'")
    print(f"Index file for {model_name} generated successfully.")
