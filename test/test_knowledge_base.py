"""Quick checks that Jenkins runs on every push. No API key or internet needed."""
import ast
import pathlib
import py_compile

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def load_docs():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "docs"):
            return ast.literal_eval(node.value)
    raise AssertionError("docs list not found in app.py")


def test_app_compiles():
    py_compile.compile(str(APP), doraise=True)


def test_knowledge_base_size():
    assert len(load_docs()) >= 100


def test_every_entry_has_a_fix():
    missing = [d for d in load_docs() if "Fix:" not in d]
    assert not missing, f"Entries without 'Fix:': {missing}"


def test_no_duplicate_entries():
    docs = load_docs()
    assert len(docs) == len(set(docs))