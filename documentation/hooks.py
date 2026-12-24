"""MkDocs hook: serve the repository's own Markdown as site pages.

The README, the pages in docs/ and the project files (CLAIMS, CHANGELOG,
ROADMAP, CONTRIBUTING) stay where they are, so GitHub and the site show the
same text. This hook adds them to the site under the names in PAGES and
rewrites their relative links: a link to another served file points at its
page, a link to docs/assets/ at the copied asset, and a link to any other
repository file (receipts, code, licences) at that file on GitHub, so
`mkdocs build --strict` passes and no link breaks.
"""

from __future__ import annotations

import os
import posixpath
import re

from mkdocs.structure.files import File

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
GITHUB = "https://github.com/darg-labs/haud"

# site page -> repository file
PAGES = {
    "index.md": "README.md",
    "api.md": "docs/api.md",
    "adapters.md": "docs/adapters.md",
    "evidence.md": "docs/evidence.md",
    "sb3.md": "docs/sb3.md",
    "experiments.md": "docs/experiments.md",
    "claims.md": "CLAIMS.md",
    "roadmap.md": "ROADMAP.md",
    "changelog.md": "CHANGELOG.md",
    "contributing.md": "CONTRIBUTING.md",
}
ASSETS_SRC = "docs/assets"
ASSETS_DST = "assets"
SOURCE = {repo: page for page, repo in PAGES.items()}

LINK = re.compile(r"(\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
SRC = re.compile(r"""(\bsrc=")([^"]+)(")""")


def on_files(files, config):
    for page, repo in PAGES.items():
        files.append(File.generated(config, page, abs_src_path=os.path.join(REPO, repo)))
    for name in sorted(os.listdir(os.path.join(REPO, ASSETS_SRC))):
        files.append(File.generated(config, f"{ASSETS_DST}/{name}",
                                    abs_src_path=os.path.join(REPO, ASSETS_SRC, name)))
    return files


DOCS_DIR = "documentation/docs"


def _rewrite(target: str, repo_file: str, page: str) -> str:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith(("#", "/")):
        return target
    path, _, anchor = target.partition("#")
    if not path:
        return target
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(repo_file), path))
    here = posixpath.dirname(page) or "."
    if resolved.startswith(DOCS_DIR + "/"):
        # a page written for the site, already a docs_dir link
        return target
    if resolved in SOURCE:
        new = posixpath.relpath(SOURCE[resolved], here)
    elif resolved.startswith(ASSETS_SRC + "/"):
        new = posixpath.relpath(ASSETS_DST + resolved[len(ASSETS_SRC):], here)
    else:
        kind = "tree" if os.path.isdir(os.path.join(REPO, resolved)) else "blob"
        new = f"{GITHUB}/{kind}/main/{resolved}"
    return f"{new}#{anchor}" if anchor else new


def on_page_markdown(markdown, page, config, files):
    repo_file = PAGES.get(page.file.src_uri)
    if repo_file is None:
        # Pages written for the site link repository files by their real path
        # (e.g. ../../docs/api.md), so the same rewrite applies to them.
        repo_file = posixpath.join(DOCS_DIR, page.file.src_uri)
    else:
        page.edit_url = f"{GITHUB}/edit/main/{repo_file}"
    fix = lambda m: m.group(1) + _rewrite(m.group(2), repo_file, page.file.src_uri) + m.group(3)  # noqa: E731
    return SRC.sub(fix, LINK.sub(fix, markdown))
