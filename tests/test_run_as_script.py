import ast
import sys
from pathlib import Path

import pytest

from georeset_photos import __file__ as package_init

MODULES = sorted(Path(package_init).parent.glob("*.py"))


def _is_script_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test).replace("'", '"') == '__name__ == "__main__"'


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_a_module_runs_as_a_script_only_after_all_its_definitions(path):
    body = ast.parse(path.read_text(encoding="utf-8")).body
    guards = [i for i, node in enumerate(body) if _is_script_guard(node)]
    if guards:
        assert guards == [len(body) - 1], f"{path.name}: the __main__ block must be the last statement"


def _type_checking_only(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"


FRONTEND_SCRIPTS = ["worksite.py", "status.py"]  # run by the frontends' own python3, without the package


@pytest.mark.parametrize("name", FRONTEND_SCRIPTS)
def test_a_frontend_script_imports_the_standard_library_only(name):
    path = Path(package_init).parent / "g5k" / name
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if not _type_checking_only(node)]
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    outside = {module for module in imported if module.split(".")[0] not in sys.stdlib_module_names}
    assert not outside, f"{name} imports {outside}"
