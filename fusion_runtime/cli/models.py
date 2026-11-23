"""`frun models list` and `frun models pull`."""
import os
from pathlib import Path
from typing import List, Optional

import typer

from fusion_runtime.cli._common import Profile, profile_config, short_path

models_app = typer.Typer(help="Download and inspect models.", no_args_is_help=True)


@models_app.command("list")
def list_models() -> None:
    """Show catalog models, whether they're installed, and which profile uses them."""
    from fusion_runtime.catalog import entries_for_profile, format_size, is_installed, load_catalog
    from fusion_runtime.config import model_dir, model_dir_source, profile_label

    root = model_dir()
    catalog = load_catalog()
    used_by = {model_id: [] for model_id in catalog}
    for profile in Profile:
        for entry in entries_for_profile(profile_config(profile, apply_env=False), catalog):
            used_by[entry.id].append(profile.value)

    typer.echo(f"Model directory: {short_path(root)}  ({model_dir_source()})\n")
    rows = [("STAGE", "MODEL", "SIZE", "STATUS", "USED BY")]
    for entry in catalog.values():
        status = "installed" if is_installed(entry, root) else "missing"
        rows.append((entry.stage, entry.id, format_size(entry.total_bytes), status, ", ".join(used_by[entry.id]) or "-"))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        typer.echo("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())

    for profile in Profile:
        missing = [e.id for e in entries_for_profile(profile_config(profile, apply_env=False), catalog)
                   if not is_installed(e, root)]
        if missing:
            flag = "" if profile is Profile.development else f" --config {profile.value}"
            typer.echo(f"\n{profile_label(profile.value)} is missing {', '.join(missing)}. Run: frun models pull{flag}")


@models_app.command("pull")
def pull(
    ids: Optional[List[str]] = typer.Argument(
        None, help="An agent file, catalog model IDs (see `frun models list`), hf:owner/repo for any "
                   "Hugging Face model, or vllm:hf:owner/repo (sglang:...) for one vLLM or SGLang loads. "
                   "Default: the agent named by FUSION_AGENT, else everything the profile needs.",
    ),
    config: Profile = typer.Option(
        Profile.development, "--config", "-c",
        help="Profile whose models to pull: development (laptops), production (an NVIDIA GPU) or hybrid."),
    whisper: bool = typer.Option(False, "--whisper", help="Only the profile's speech-to-text model."),
    llm: bool = typer.Option(False, "--llm", help="Only the profile's LLM."),
    kokoro: bool = typer.Option(False, "--kokoro", help="Only the profile's text-to-speech model."),
    vad: bool = typer.Option(False, "--vad", help="Nothing to download: the voice activity detector ships with fusion-runtime-core."),
    force: bool = typer.Option(False, "--force", help="Download again even if already installed."),
) -> None:
    """Download models into the model directory."""
    from fusion_runtime.catalog import (
        ChooseAModel,
        ModelAccessDenied,
        UnknownModelError,
        entries_for_profile,
        format_size,
        get_entries,
        hf_reference,
        is_hf_downloaded,
        is_installed,
        load_catalog,
        pull_hf,
    )
    from fusion_runtime.catalog.download import (
        DownloadError,
        bytes_to_download,
        check_disk_space,
        pull_for_engine,
    )
    from fusion_runtime.catalog.download import pull as pull_entry
    from fusion_runtime.config import model_dir

    catalog = load_catalog()
    ids = list(ids or [])

    # An agent file already says which models it wants, so `frun models pull
    # agent.py` should pull exactly those — asking for a profile as well is
    # asking the same question twice, and the two answers can differ.
    from fusion_runtime.config import AGENT_ENV

    agent_files = [i for i in ids if i.endswith(".py")]
    ids = [i for i in ids if i not in agent_files]
    if not agent_files and not ids and os.getenv(AGENT_ENV):
        agent_files = [os.environ[AGENT_ENV]]
    wanted = None
    if agent_files:
        from fusion_runtime.agent import load_agent

        try:
            wanted = load_agent(agent_files[0]).config()
        except ValueError as e:  # AgentError is a ValueError
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
        typer.echo(f"From {short_path(Path(agent_files[0]))}")

    hf_refs = [i for i in ids if i.startswith("hf:")]
    # vllm:hf:owner/repo, sglang:hf:...: into Hugging Face's cache, where the engine loads it from
    engine_refs = [i.split(":", 1)[1] for i in ids if i.startswith(("vllm:hf:", "sglang:hf:"))]
    ids = [i for i in ids if not i.startswith(("vllm:", "sglang:"))]
    if wanted is not None:  # an agent can name Hugging Face models directly
        from fusion_runtime.llm_server import launchable
        from fusion_runtime.resolver import SERVED_RUNTIMES

        stages = [getattr(wanted, stage, None) for stage in ("stt", "llm", "tts")]
        # A model on a server is that server's to load: ours to fetch only for one frun up starts
        # (vLLM, SGLang). llama-server is started by you, with your own model file.
        hf_refs += [s.model for s in stages if s is not None and s.model.startswith("hf:")
                    and getattr(s, "runtime", None) not in SERVED_RUNTIMES]
        if wanted.llm is not None and (wanted.llm.model or "").startswith("hf:") and launchable(wanted.llm):
            engine_refs.append(wanted.llm.model)
    try:
        chosen = get_entries([i for i in ids if i not in hf_refs], catalog)
    except UnknownModelError as e:
        typer.echo(f"Error: {e}", err=True)
        for given in ids:
            if "/" in given and not given.startswith("hf:"):  # a Hugging Face repo, written without the prefix
                typer.echo(f"\nFor a Hugging Face model, write: frun models pull hf:{given}", err=True)
                break
        raise typer.Exit(1)

    for ref in dict.fromkeys(engine_refs):  # the agent's model, named again on the command line: once
        try:
            fetched = pull_for_engine(ref, log=typer.echo, force=force)
        except (ModelAccessDenied, DownloadError) as e:
            typer.echo(f"✗ {e}", err=True)
            if not isinstance(e, ModelAccessDenied):
                typer.echo("Check your internet connection and run the same command again.", err=True)
            raise typer.Exit(1)
        typer.echo(f"✓ {ref} {'ready' if fetched else 'already downloaded'} for vLLM / SGLang")
    if engine_refs and not ids and not agent_files and not any((whisper, llm, kokoro, vad)):
        return
    if vad:
        typer.echo("✓ Silero VAD ships inside fusion-runtime-core: nothing to download")
        if not any((whisper, llm, kokoro)) and not ids:
            return

    stages = {s for s, on in (("stt", whisper), ("llm", llm), ("tts", kokoro)) if on}
    if stages or not ids:
        profile_entries = entries_for_profile(wanted or profile_config(config), catalog)
        chosen += [e for e in profile_entries if not stages or e.stage in stages]
        for stage in sorted(stages - {e.stage for e in profile_entries}):
            where = "agent" if wanted is not None else f"{config.value} profile"
            typer.echo(f"The {where} has no local {stage} model to pull.", err=True)
    chosen = list({e.id: e for e in chosen}.values())  # de-duplicate, keep order

    root = model_dir()
    todo = [e for e in chosen if force or not is_installed(e, root)]
    typer.echo(f"Model directory: {short_path(root)}")

    for ref in hf_refs:  # any Hugging Face model, not just the catalog
        try:
            repo, revision, _ = hf_reference(ref)
            if is_hf_downloaded(root, repo, revision) and not force:
                typer.echo(f"✓ {ref} already downloaded")
                continue
            typer.echo(f"↓ {ref}")
            pull_hf(ref, root, log=typer.echo, force=force)
        except (ModelAccessDenied, ChooseAModel) as e:
            typer.echo(f"✗ {e}", err=True)  # nothing to retry: the answer is in the message
            raise typer.Exit(1)
        except DownloadError as e:
            typer.echo(f"✗ {e}", err=True)
            typer.echo("Check your internet connection and run the same command again.", err=True)
            raise typer.Exit(1)
        typer.echo(f"✓ {ref} ready")
    if hf_refs and not chosen:
        return
    for entry in chosen:
        if entry not in todo:
            typer.echo(f"✓ {entry.id} already installed")
    if not todo:
        return

    needed = sum(bytes_to_download(e, root, force) for e in todo)
    try:
        check_disk_space(needed, root)
    except DownloadError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Downloading {len(todo)} model{'s' if len(todo) > 1 else ''} ({format_size(needed)})")
    for entry in todo:
        typer.echo(f"↓ {entry.id}  {entry.description} [{entry.license}]")
        try:
            pull_entry(entry, root, force=force, log=typer.echo)
        except DownloadError as e:
            typer.echo(f"✗ {e}", err=True)
            typer.echo("Check your internet connection and run the same command again.", err=True)
            raise typer.Exit(1)
        typer.echo(f"✓ {entry.id} ready")
