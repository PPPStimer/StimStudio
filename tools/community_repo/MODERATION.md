# Moderation

## Files

| Path | What |
|------|------|
| `index.csv` | One row per project (columns below). StimStudio reads this file |
| `projects/*.stimzip` | The packages: a `.stimproj` and, at most, small media under `media/` |
| `scripts/validate_package.py` | The checks. Run it locally with `python scripts/validate_package.py file.stimzip` |
| `scripts/process_submission.py` | Used by the submission workflow: issue → package + row |
| `scripts/update_ratings.py` | Used by the rating workflow |
| `.github/workflows/submission.yml` | Checks a submission and opens a pull request |
| `.github/workflows/ratings.yml` | Daily, and after `index.csv` changes: copies votes into `index.csv` and opens rating issues for new projects |

### `index.csv` columns

| Column | Meaning |
|--------|---------|
| `id` | Unique: lowercase letters, digits and `-`. Never change it |
| `title`, `author`, `tags` | Shown in StimStudio. Tags are separated by `;` |
| `video_fingerprint` | sha256 of the video's size and three 1 MiB chunks (start, middle, end) |
| `video_duration_s`, `video_size`, `video_name` | For "possibly the same video" (another download, a re-encode) |
| `project_url` | `projects/<id>.stimzip`, or an https URL |
| `rating`, `votes` | Written by the rating workflow: 5 × (👍 + 1) / (votes + 2) |
| `app_version` | The StimStudio version that made it. Older versions warn before opening |
| `sha256_package` | sha256 of the package. StimStudio refuses a file that doesn't match |

## A submission

1. A user opens an issue titled `[project] …` with an attached `.stimzip` and a CSV block.
2. **Validate submission** runs. It comments the result: errors, size and the safety check
   summary (serious and other issues, with times). When the checks pass, it opens a pull
   request that adds the package and the row.
3. Review the pull request:
   - the comment's safety summary;
   - that the title, tags and author contain no links and nothing offensive;
   - that the project is not a copy of one already listed.

   Merge it, or close it with a reason in the issue.
4. After the merge, **Update ratings** opens the project's `Rate:` issue.

If a user edits the issue, the check runs again.

## Removing a project

Delete its row from `index.csv` and its file from `projects/`, then close its `Rate:`
issue. StimStudio picks the change up within a day.

## Repository settings

These are set by `community_repo.sh`; check them if workflows fail:
- **Settings → Actions → General → Workflow permissions**: *Read and write*, and *Allow
  GitHub Actions to create and approve pull requests*.
- The labels `submission` and `rating`.
