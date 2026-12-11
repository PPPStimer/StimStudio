"""Turn a submission issue into repository changes (run by the workflow).

Reads the issue body from ``ISSUE_BODY``, takes the proposed index row from its
```csv block and the attached .stimzip from its link, validates them with
``validate_package.py`` and, when they pass, writes ``projects/<id>.stimzip``
and appends the row to ``index.csv`` (rating and votes reset). The result is
written to ``result.json`` for the workflow's comment.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import validate_package as vp  # noqa: E402

ATTACHMENT = re.compile(r"https://github\.com/(?:user-attachments/files|[\w.-]+/[\w.-]+/files)"
                        r"/\d+/[^\s)\]]+\.stimzip", re.I)


def proposed_row(body: str) -> str | None:
    m = re.search(r"```csv\s*\n(.*?)```", body, re.S)
    if not m:
        return None
    lines = [ln for ln in m.group(1).splitlines() if ln.strip()]
    return lines[-1] if lines and not lines[-1].startswith("id,") else None


def main() -> int:
    body = os.environ.get("ISSUE_BODY", "")
    result = {"ok": False, "errors": [], "notes": []}
    row_line = proposed_row(body)
    link = ATTACHMENT.search(body)
    if row_line is None:
        result["errors"].append("no index row: keep the ```csv block StimStudio filled in")
    if link is None:
        result["errors"].append("no .stimzip attached: drag the package into the issue")
    if result["errors"]:
        Path("result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return 1

    tmp = ROOT / "submission.stimzip"
    req = urllib.request.Request(link.group(0), headers={"User-Agent": "community-bot"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - github.com only
        tmp.write_bytes(resp.read(vp.MAX_BYTES + 1))
    code = vp.main([str(tmp), "--row", row_line, "--json", "result.json"])
    result = json.loads(Path("result.json").read_text(encoding="utf-8"))
    if code != 0:
        tmp.unlink(missing_ok=True)
        return 1

    row = result["row"]
    index = ROOT / "index.csv"
    existing = list(csv.DictReader(io.StringIO(index.read_text(encoding="utf-8"))))
    if any(r["id"] == row["id"] for r in existing):
        result["ok"] = False
        result["errors"].append(f"the id {row['id']} is taken: change the title and resubmit")
        Path("result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        tmp.unlink(missing_ok=True)
        return 1
    target = ROOT / "projects" / f"{row['id']}.stimzip"
    target.parent.mkdir(exist_ok=True)
    tmp.replace(target)
    row.update(project_url=f"projects/{row['id']}.stimzip", rating="0", votes="0")
    with open(index, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=list(vp.COLUMNS), lineterminator="\n").writerow(row)
    Path("result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"added {row['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
