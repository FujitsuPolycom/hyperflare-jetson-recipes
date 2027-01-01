# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model recipes for Jetson / hyper-constrained targets."""

from pathlib import Path

from ignition.declaration import Recipe
from ignition.registry import (
    ResolvedModel,
    aliases as _aliases,
    resolve as _resolve,
)


def recipes() -> tuple[Recipe, ...]:
    from .flux2_klein_sm87.recipe import RECIPE as flux2_klein_sm87
    from .ternary_bonsai.recipe import RECIPE as ternary_bonsai
    from .ternary_bonsai_9b.recipe import RECIPE as ternary_bonsai_9b
    from .z_image_turbo_sm87.recipe import RECIPE as z_image_turbo_sm87

    return (ternary_bonsai, ternary_bonsai_9b, z_image_turbo_sm87, flux2_klein_sm87)


def aliases() -> tuple[str, ...]:
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    return _resolve(model, hub_cache, recipes=recipes())
