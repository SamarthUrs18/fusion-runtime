"""The model catalog: which models fusion-runtime can download, and where they go.

The catalog itself lives in fusion-runtime-core (`fusion_runtime_core.catalog`); what a
fusion-runtime profile needs from it is worked out here.
"""
from typing import Optional

from fusion_runtime_core.catalog import (  # noqa: F401  (re-exported)
    HF_TOKEN_ENV,
    STAGES,
    ChooseAModel,
    DownloadError,
    ModelAccessDenied,
    ModelEntry,
    UnknownModelError,
    format_size,
    get_entries,
    hf_expected_bytes,
    hf_local_dir,
    hf_reference,
    is_hf_downloaded,
    is_installed,
    load_catalog,
    missing_files,
    pull_hf,
)


def entries_for_profile(config, catalog: Optional[dict[str, ModelEntry]] = None) -> list[ModelEntry]:
    """The catalog entries a PipelineConfig needs downloaded, in stage order."""
    from fusion_runtime.config import Provider

    catalog = catalog or load_catalog()
    local_providers = {"stt": Provider.FASTER_WHISPER, "llm": Provider.LLAMA_CPP, "tts": Provider.KOKORO}
    wanted = {}
    for stage, provider in local_providers.items():
        stage_config = getattr(config, stage)
        ref = stage_config.model
        if ref.startswith(("http://", "https://")) or (not stage_config.runtime and stage_config.provider != provider):
            continue  # served by an endpoint, or by something the catalog doesn't cover
        wanted[stage] = {ref, f"stt/{ref}"} if stage == "stt" else {ref}
    needed = []
    for entry in catalog.values():
        if entry.stage in wanted and (entry.path in wanted[entry.stage] or entry.id in wanted[entry.stage]):
            needed.append(entry)
    return sorted(needed, key=lambda e: STAGES.index(e.stage))
