r"""Collect the program's user-visible English strings and report translation coverage.

    python tools/i18n_extract.py            # coverage per language
    python tools/i18n_extract.py --missing ru [--limit 50]   # untranslated strings
    python tools/i18n_extract.py --dump strings.json         # every string found

Strings are found with the ``ast`` module in ``stimstudio/``: literal strings
and f-strings (an f-string becomes a pattern, its ``{…}`` parts numbered
``{0}``, ``{1}``…, the same form the catalogs use). Docstrings, logging calls,
identifiers, paths, key sequences and style sheets are left out. The catalogs
are ``stimstudio/resources/i18n/<lang>.json`` (``{"English": "translation"}``);
see ``stimstudio/i18n.py``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "stimstudio"
CATALOGS = PKG / "resources" / "i18n"
#: not user interface: command-line output, the build self-test, protocol constants
SKIP_FILES = {"__main__.py", "selftest.py", "i18n.py", "outputs/wsclient.py"}
sys.path.insert(0, str(ROOT))

SKIP_CALLS = {"debug", "info", "warning", "error", "exception", "critical_log",
              "getLogger", "setObjectName", "objectName", "setProperty", "property", "value",
              "setValue", "contains", "remove", "findChild", "findChildren", "startswith",
              "endswith", "split", "join", "replace", "strip", "get", "pop", "setdefault",
              "format", "encode", "decode", "open", "Path", "with_suffix", "glob", "rglob",
              "setStyleSheet", "QColor", "mkPen", "mkBrush", "QKeySequence", "setShortcut",
              "setShortcuts", "connect", "getattr", "setattr", "hasattr", "isinstance",
              "QFont", "re", "compile", "match", "search", "sub", "fullmatch", "struct",
              "pack", "unpack", "dtype", "astype", "loads", "dumps", "register_effect",
              "load_parthwl", "call", "post", "emit_log", "environ", "setFamily",
              "setObjectName", "addSection"}
IDENT = re.compile(r"^[a-z0-9_./:#%@\-+=*,<>()\[\]|!?;~^$\\]*$")
KEYSEQ = re.compile(r"^((Ctrl|Alt|Shift|Meta)\+)+\S+$|^(F\d{1,2}|Esc|Space|Del|Delete|Enter|"
                    r"Return|Tab|Home|End|PgUp|PgDown|Up|Down|Left|Right)$")
CSS = re.compile(r"[{;]\s*[a-z-]+\s*:|^\s*[A-Za-z#.]+\s*\{|qlineargradient|rgba?\(")
HAS_WORD = re.compile(r"[A-Za-z]{2}")


def _is_docstring(node, parents) -> bool:
    p = parents.get(node)
    if not isinstance(p, ast.Expr):
        return False
    gp = parents.get(p)
    body = getattr(gp, "body", None)
    return isinstance(body, list) and body and body[0] is p


def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def keep(s: str) -> bool:
    t = s.strip()
    if len(t) < 2 or not HAS_WORD.search(t):
        return False
    if IDENT.match(t) or KEYSEQ.match(t) or CSS.search(t):
        return False
    if t.startswith(("#", "http://", "https://", "%", "*.")) or t.endswith((".py", ".json")):
        return False
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t) and not t[0].isupper():
        return False                              # an identifier
    if re.fullmatch(r"[A-Z0-9_]+", t) and ("_" in t or len(t) > 5):
        return False                              # a CONSTANT or an enum name
    if re.fullmatch(r"(?:[A-Z][a-z0-9]+){2,}", t) or re.search(r"\w\[\w", t):
        return False                              # a class name or a type hint
    if re.fullmatch(r"\{0\}[A-Z]\w*", t) or re.fullmatch(r"[0-9A-F]{8}-[0-9A-F-]{27}", t):
        return False                              # a class name pattern, a GUID
    return True


def pattern_of(node: ast.JoinedStr) -> str | None:
    """f"Saved {path} in {n} s" → "Saved {0} in {1} s"."""
    parts, k = [], 0
    for v in node.values:
        if isinstance(v, ast.Constant):
            parts.append(str(v.value).replace("{", "{{").replace("}", "}}"))
        else:
            parts.append("{%d}" % k)
            k += 1
    text = "".join(parts)
    literal = re.sub(r"\{\d+\}", "", text)
    return text if k and keep(literal) else None


def scan_file(path: Path) -> dict[str, list[str]]:
    """String → ``file:line`` places."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    found: dict[str, list[str]] = {}
    rel = path.relative_to(ROOT).as_posix()

    def skipped(node) -> bool:
        p = node
        while p in parents:
            q = parents[p]
            if isinstance(q, ast.Call) and _call_name(q) in SKIP_CALLS and p is not q.func:
                return True
            if isinstance(q, ast.Dict) and p in q.keys:
                return True
            if isinstance(q, ast.Subscript) and p is q.slice:
                return True
            if isinstance(q, ast.Compare):
                return True
            if isinstance(q, (ast.JoinedStr, ast.FormattedValue)) and q is not node:
                return True
            if isinstance(q, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                break
            p = q
        return False

    for node in ast.walk(tree):
        text = None
        if isinstance(node, ast.JoinedStr):
            if not skipped(node):
                text = pattern_of(node)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if isinstance(parents.get(node), ast.JoinedStr):
                continue
            if _is_docstring(node, parents) or skipped(node):
                continue
            call = parents.get(node)
            explicit = isinstance(call, ast.Call) and _call_name(call) == "tr" and node.value.strip()
            if explicit or keep(node.value):            # tr("…") always counts
                text = node.value
        if text:
            found.setdefault(text, []).append(f"{rel}:{getattr(node, 'lineno', 0)}")
    return found


#: shown through a variable or a conditional: the output states, the master bus
EXTRA = ("disconnected", "connecting", "connected", "master")


def collect() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {k: ["(EXTRA)"] for k in EXTRA}
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts or path.relative_to(PKG).as_posix() in SKIP_FILES:
            continue
        for k, v in scan_file(path).items():
            out.setdefault(k, []).extend(v)
    return out


def load_catalog(lang: str) -> dict[str, str]:
    path = CATALOGS / f"{lang}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--missing", metavar="LANG")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", metavar="FILE")
    ap.add_argument("--unused", metavar="LANG", help="catalog keys no longer in the code")
    args = ap.parse_args()
    strings = collect()
    if args.dump:
        Path(args.dump).write_text(json.dumps(strings, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
        print(f"{len(strings)} strings -> {args.dump}")
        return 0
    if args.missing:
        cat = load_catalog(args.missing)
        missing = [s for s in strings if s not in cat]
        for s in missing[:args.limit or None]:
            print(json.dumps(s, ensure_ascii=False))
        print(f"# {len(missing)} missing", file=sys.stderr)
        return 0
    if args.unused:
        cat = load_catalog(args.unused)
        for k in cat:
            if k not in strings:
                print(json.dumps(k, ensure_ascii=False))
        return 0
    from stimstudio.i18n import LANGUAGES
    total = len(strings)
    chars = sum(len(s) for s in strings)
    print(f"{total} strings ({chars} characters) in the code")
    for lang in LANGUAGES:
        if lang == "en":
            continue
        cat = load_catalog(lang)
        done = sum(1 for s in strings if s in cat)
        done_chars = sum(len(s) for s in strings if s in cat)
        print(f"  {lang}: {done}/{total} strings ({done / max(1, total):.0%}), "
              f"{done_chars / max(1, chars):.0%} of the text")
    return 0


if __name__ == "__main__":
    sys.exit(main())
