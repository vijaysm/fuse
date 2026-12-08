#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Refuse any project source file that does not carry an SPDX licence identifier.

Rule: every tracked source file outside the vendored `upstream/` tree carries
`SPDX-License-Identifier: BSD-3-Clause` (the licence in LICENSE) in one of its
first HEADER_WINDOW lines. Data files (graphs, goldens, mutation records,
docs) are not sources and are not checked.

Walks `git ls-files` (or an explicit file list passed on the command line) and
reports every applicable file that lacks the identifier. `--fix` inserts the
identifier as the file's first line, in that language's comment syntax, after
a shebang line if there is one. Files that tools/gen-abi.py generates get the
line from the generator's own banners, so `--fix` must not be the only fix for
them: regenerate with `python3 tools/gen-abi.py --write` instead.

Exit 0 on a clean tree; exit 1 and print every violation otherwise (the same
accumulate-and-report convention as tools/check-ascii.py).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LICENCE = "BSD-3-Clause"
TAG = f"SPDX-License-Identifier: {LICENCE}"
HEADER_WINDOW = 5

EXCLUDE_DIR_PREFIXES = [
    ("upstream/", "vendored parent trees staged for removal; byte-identical to "
                  "their manifest (tools/verify-import.py), never edited"),
]

# Comment syntax per kind of source. C sources and the ABI .def use a block
# comment: tools/gen-abi.py's tokenizer reads the .def, and the generated C
# headers are plain C11.
LINE_SLASH = "// {}"
BLOCK_C = "/* {} */"
HASH = "# {}"
BANG = "! {}"

SUFFIX_STYLE = {
    ".cpp": LINE_SLASH,
    ".hpp": LINE_SLASH,
    ".cc": LINE_SLASH,
    ".cu": LINE_SLASH,
    ".h": BLOCK_C,
    ".c": BLOCK_C,
    ".def": BLOCK_C,
    ".f90": BANG,
    ".F90": BANG,
    ".py": HASH,
    ".cmake": HASH,
    ".sh": HASH,
}

NAME_STYLE = {
    "CMakeLists.txt": HASH,
}


def style_for(rel: str) -> str | None:
    p = Path(rel)
    if p.name in NAME_STYLE:
        return NAME_STYLE[p.name]
    if rel.startswith(".github/workflows/") and p.suffix in (".yml", ".yaml"):
        return HASH
    if p.suffix == ".in":
        inner = Path(p.stem).suffix
        if inner in (".hpp", ".h"):
            return LINE_SLASH if inner == ".hpp" else BLOCK_C
        if inner == ".cmake":
            return HASH
        return None
    return SUFFIX_STYLE.get(p.suffix)


def excluded(rel: str) -> bool:
    return any(rel.startswith(prefix) for prefix, _ in EXCLUDE_DIR_PREFIXES)


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=root, check=True,
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


def has_tag(text: str) -> bool:
    return any(TAG in line for line in text.splitlines()[:HEADER_WINDOW])


def insert_tag(text: str, style: str) -> str:
    line = style.format(TAG) + "\n"
    if text.startswith("#!"):
        first, _, rest = text.partition("\n")
        return first + "\n" + line + rest
    return line + text


def main(argv: list[str]) -> int:
    fix = "--fix" in argv
    paths = [a for a in argv if not a.startswith("--")]
    root = Path(__file__).resolve().parent.parent
    files = paths or tracked_files(root)
    missing: list[str] = []
    fixed = 0
    for rel in files:
        if excluded(rel):
            continue
        style = style_for(rel)
        if style is None:
            continue
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if has_tag(text):
            continue
        if fix:
            path.write_text(insert_tag(text, style), encoding="utf-8")
            fixed += 1
        else:
            missing.append(rel)
    if fix:
        print(f"check-spdx: inserted the identifier into {fixed} file(s)")
        return 0
    if missing:
        for rel in missing:
            print(f"{rel}: no '{TAG}' in the first {HEADER_WINDOW} lines")
        print(f"check-spdx: {len(missing)} file(s) without a licence identifier "
              f"(run `python3 tools/check-spdx.py --fix`)")
        return 1
    print("check-spdx: every project source carries an SPDX licence identifier")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
