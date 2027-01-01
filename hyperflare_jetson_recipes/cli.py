# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for Hyperflare Jetson recipes."""

import os
from pathlib import Path
import sys

# Keep cuBLAS/cuBLASLt from reserving 20-40 MiB of workspace slabs on Jetson's 8 GB unified memory.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")

from ignition.cli import main as ignition_main
from ignition.cli import parse_args as ignition_parse_args

from .recipes import recipes


def _recipes_for(argv):
    tokens = sys.argv[1:] if argv is None else argv
    return () if tokens and tokens[0] == "export-adapter" else recipes()


def _export_adapter_handler(args) -> int:
    from .components.q4_adapter import cli_export_adapter

    return cli_export_adapter(args)


def register_export_adapter_command(add_command) -> None:
    """Register the offline SM87 Q4_G128/dense LoRA/LoKR `export-adapter` subcommand."""
    sub = add_command(
        "export-adapter",
        _export_adapter_handler,
        "prepare and export a signed LoRA or LoKR weight-patching adapter core for a prepared base core",
    )
    sub.add_argument("--base-core", required=True, metavar="CORE", help="prepared signed base core directory, file, or cache entry")
    sub.add_argument("--adapter", required=True, metavar="SOURCE", help="local .safetensors file, directory, or Hugging Face adapter repo ID")
    sub.add_argument("--name", metavar="ID", help="adapter identifier exposed by GET /v1/adapters (default: derived from --adapter)")
    sub.add_argument("--weight-name", metavar="FILE", help="specific .safetensors filename when --adapter holds multiple files")
    sub.add_argument("--default-scale", type=float, default=1.0, metavar="FLOAT", help="default adapter scale when requests omit scale (default: 1.0)")
    sub.add_argument("--output", type=Path, metavar="PATH", help="explicit destination directory or packed file")
    sub.add_argument("--form", choices=("directory", "packed"), default="directory", help="payload container form (default: directory)")
    sub.add_argument("--deployment", metavar="ID", help="select one deployment from a multi-deployment base core")
    sub.add_argument("--gpu", type=int, default=0, metavar="INDEX", help="process-local GPU ordinal used to capture the adapter graph (default: 0)")
    sub.add_argument("--official-source", metavar="URL", help="published repository URL when signing with a production key")
    sub.add_argument("--publisher-key", dest="publisher_keys", action="append", type=Path, default=[], help="trusted public publisher profile authenticating the base core; repeatable")
    sub.add_argument("--development-publisher", type=Path, help="source development public profile (default: beside config)")


def parse_args(argv=None):
    """Parse `ignition-jetson` CLI arguments including Jetson-owned commands."""
    return ignition_parse_args(
        argv,
        recipes=_recipes_for(argv),
        prog="ignition-jetson",
        extra_commands=(register_export_adapter_command,),
    )


def main(argv=None) -> int:
    package_root = Path(__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=_recipes_for(argv),
        prog="ignition-jetson",
        source_roots=(("hyperflare_jetson_recipes", package_root),),
        extra_commands=(register_export_adapter_command,),
    )


if __name__ == "__main__":
    raise SystemExit(main())
