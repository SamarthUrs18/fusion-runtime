"""The model catalog: which models can be downloaded, their sizes and licences, and where they go.

Reading it needs nothing beyond the standard library; downloading needs huggingface-hub
(`pip install "fusion-runtime-core[speech]"`). For apps, `fusion_runtime_core.models` wraps it.
"""
from fusion_runtime_core.catalog.download import (
    HF_TOKEN_ENV,
    ChooseAModel,
    DownloadError,
    ModelAccessDenied,
    hf_expected_bytes,
    hf_local_dir,
    hf_reference,
    is_hf_downloaded,
    pull_hf,
)
from fusion_runtime_core.catalog.entries import (
    STAGES,
    ModelEntry,
    UnknownModelError,
    format_size,
    get_entries,
    is_installed,
    load_catalog,
    missing_files,
)
