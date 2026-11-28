import importlib
import importlib.abc
import importlib.util
import json
import sys
import types
from pathlib import Path

_STUB_ROOTS = {
    "pygame",
    "panda3d",
    "direct",
    "cv2",
    "torch",
    "tqdm",
    "psutil",
    "geopandas",
    "gltf",
    "gltflib",
    "trimesh",
    "progressbar",
    "yapf",
    "seaborn",
    "lmdb",
    "open3d",
    "skimage",
    "bind",
    "stable_baselines3",
}


class _StubType(type):
    def __getattr__(cls, name):
        return _StubType(name, (object, ), {"__init__": lambda self, *a, **kw: None})


class _StubModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _StubType(name, (object, ), {"__init__": lambda self, *a, **kw: None})


class _MissingDepFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in _STUB_ROOTS:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


if (
    any(importlib.util.find_spec(pkg) is None for pkg in ("pygame", "panda3d"))
    and not any(type(finder).__name__ == "_MissingDepFinder" for finder in sys.meta_path)
):
    sys.meta_path.append(_MissingDepFinder())


def test_profile_metaurban_uses_metaurban_utils():
    module = importlib.import_module("metaurban.tests.test_env.profile_metaurban")
    from metaurban.utils import print_source, setup_logger

    assert module.setup_logger is setup_logger
    assert callable(print_source)


def test_config_system_notebook_has_no_metadrive_utils_import():
    repo_root = Path(__file__).resolve().parents[3]
    notebook_path = repo_root / "documentation" / "source" / "config_system.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_sources = [
        "".join(cell.get("source", [])) for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    ]
    assert all("metadrive.utils" not in source for source in code_sources)
    assert any("from metaurban.utils import print_source" in source for source in code_sources)
