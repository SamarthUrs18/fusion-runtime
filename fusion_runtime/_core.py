"""Old `fusion_runtime.*` paths for modules that now live in fusion-runtime-core.

Each such path is the core module itself, not a copy: `fusion_runtime.engine.text is
fusion_runtime_core.engine.text`, so classes, module state and monkeypatching all stay shared.
"""
import importlib
import sys
from types import ModuleType
from typing import Iterable


def alias(name: str, submodules: Iterable[str] = ()) -> ModuleType:
    """Make `name` (a fusion_runtime.* module) the matching fusion_runtime_core.* module.

    Called from the old module's own file: once it returns, the import system hands out the
    core module under the old name. A package aliased whole lists its submodules, so they
    resolve to core too instead of being looked for again under the old name.
    """
    core_name = "fusion_runtime_core" + name[len("fusion_runtime"):]
    module = importlib.import_module(core_name)
    for sub in submodules:
        sys.modules[f"{name}.{sub}"] = importlib.import_module(f"{core_name}.{sub}")
    sys.modules[name] = module
    return module
