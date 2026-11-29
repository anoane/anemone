# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model parts of the convert tools beside this file. A model's part of a tool is the Python file
tools/models/<folder>/convert/<file name> that the tool imports for what is the model's own: make_pack.py's
pack_units.py (the name a pack carries, the model table, the self-test's model) and front_end_tables.py's
pretokenizer.py (the pre-tokenizer of the front-end tables). A run takes the folder its --model names, else the one
model folder that holds the file, and refuses several without --model, so that another model needs no edit here.
Convert tool: not part of the engine.
"""
import functools
import glob
import importlib.util
import os

MODELS_DIRECTORY = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "models"))
PART_FOLDER = "convert"                                    # a model's part of a tool lies in its folder's convert/
run_model_folder = None                                    # the run's --model: set once, by the tool's main()


class ModelPartError(Exception):
    """No model part to take: none or several without --model, or --model names no folder that holds it."""


@functools.lru_cache(maxsize = None)
def part_in(file_name, model_folder):
    """The module of the model part file_name in model_folder, or in the one folder that holds it (None)."""
    if model_folder is None:
        paths = sorted(glob.glob(os.path.join(glob.escape(MODELS_DIRECTORY), "*", PART_FOLDER, file_name)))
        if len(paths) != 1:
            folders = ", ".join(os.path.basename(os.path.dirname(os.path.dirname(path))) for path in paths)
            raise ModelPartError(f"{len(paths)} model folders of {MODELS_DIRECTORY} hold {PART_FOLDER}/{file_name}"
                                 f" ({folders or 'none'}): --model names the one to take")
        path = paths[0]
    else:
        path = os.path.join(MODELS_DIRECTORY, model_folder, PART_FOLDER, file_name)
        if os.path.basename(model_folder) != model_folder or not os.path.isfile(path):
            raise ModelPartError(f"--model={model_folder}: there is no {path}")
    specification = importlib.util.spec_from_file_location(os.path.splitext(file_name)[0], path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def model_part(file_name):
    """The run's model part file_name."""
    return part_in(file_name, run_model_folder)
