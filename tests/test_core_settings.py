"""fusion-runtime-core's plain settings and fusion-runtime's PipelineConfig must agree.

The engine reads either one (`config.vad.*`, `config.turn_detection.*`), so a default changed in
one place and not the other would make the core behave differently from the full runtime.
"""
import dataclasses

from fusion_runtime.config import PipelineConfig, TurnDetectionConfig, VADConfig

from fusion_runtime_core.config import EngineSettings, TurnSettings, VADSettings


def _defaults(dataclass_type):
    return {f.name: (f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default)
            for f in dataclasses.fields(dataclass_type)}


def _check(core_type, full_type, core_only=()):
    core = _defaults(core_type)
    full = full_type().model_dump()
    for name, value in core.items():
        if name in core_only:
            continue
        assert name in full, f"{core_type.__name__}.{name} has no counterpart in {full_type.__name__}"
        assert value == full[name], f"{name}: core {value!r}, full {full[name]!r}"
    missing = set(full) - set(core) - {"provider"}  # provider: the full package picks implementations by name
    assert not missing, f"{full_type.__name__} has settings the core doesn't: {sorted(missing)}"


def test_turn_settings_match():
    _check(TurnSettings, TurnDetectionConfig)


def test_vad_settings_match():
    _check(VADSettings, VADConfig, core_only=("sample_rate",))


def test_engine_settings_sample_rate_matches():
    assert EngineSettings().sample_rate == PipelineConfig().sample_rate
