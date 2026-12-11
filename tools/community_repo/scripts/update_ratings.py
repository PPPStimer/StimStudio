"""Daily: copy 👍/👎 of each project's rating issue into index.csv.

Each project in index.csv has one open issue labelled ``rating`` whose body
holds ``project-id: <id>``. ``--create-missing`` opens that issue for new
projects. Rating = 5 × (up + 1) / (up + down + 2): a smoothed share of 👍, so a
single vote doesn't jump to 0 or 5. Needs ``GITHUB_TOKEN`` and
``GITHUB_REPOSITORY``.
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

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.github.com"


def api(method: str, path: str, data: dict | None = None):
    req = urllib.request.Request(
        API + path, method=method, data=json.dumps(data).encode() if data else None,
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                 "Accept": "application/vnd.github+json", "User-Agent": "community-bot"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return json.loads(resp.read() or b"null")


def rating_issues(repo: str) -> dict[str, dict]:
    out, page = {}, 1
    while True:
        issues = api("GET", f"/repos/{repo}/issues?labels=rating&state=all&per_page=100&page={page}")
        if not issues:
            return out
        for issue in issues:
            m = re.search(r"project-id:\s*([a-z0-9-]+)", issue.get("body") or "")
            if m:
                out[m.group(1)] = issue
        page += 1


def score(up: int, down: int) -> float:
    return round(5.0 * (up + 1) / (up + down + 2), 2)


def main(argv=None) -> int:
    create = "--create-missing" in (argv if argv is not None else sys.argv[1:])
    repo = os.environ["GITHUB_REPOSITORY"]
    index = ROOT / "index.csv"
    text = index.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    fields, rows = reader.fieldnames, list(reader)
    issues = rating_issues(repo)
    for row in rows:
        issue = issues.get(row["id"])
        if issue is None:
            if create:
                api("POST", f"/repos/{repo}/issues", {
                    "title": f"Rate: {row['title']}", "labels": ["rating"],
                    "body": f"project-id: {row['id']}\n\nVote with 👍 or 👎 on this post "
                            "(not in comments). The rating updates once a day."})
            continue
        reactions = issue.get("reactions") or {}
        up, down = int(reactions.get("+1", 0)), int(reactions.get("-1", 0))
        row["rating"], row["votes"] = f"{score(up, down):g}", str(up + down)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if buf.getvalue() != text:
        index.write_text(buf.getvalue(), encoding="utf-8")
        print("index.csv updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
