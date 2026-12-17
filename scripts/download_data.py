"""
download_data.py, download the SkillCorner open data used by this project and verify every file
============================
Fetches the 20 A-League 2024/25 matches from github.com/SkillCorner/opendata at a pinned commit
(match sheet, dynamic events and tracking for each match) and, unless --skip-pose is given, the two
full-match body pose archives from huggingface.co/datasets/SkillCorner/opendata-bodypose at a pinned
revision. Every file is checked against the size and sha256 listed in scripts/data_manifest.json.
Files already present with the right checksum are skipped, so the script can be re-run after an
interruption. Only the Python standard library is used.

Input  network access (about 1.9 GB, plus 1.3 GB of body pose unless --skip-pose)
Output <dest>/matches.json, LICENSE, README.md, matches/<id>/<id>_{match.json,dynamic_events.csv,
       tracking_extrapolated.jsonl}, bodypose/raw/<id>.jsonl.zip; prints one line per file

Usage
  python scripts/download_data.py                  # into data/, which the pipeline reads by default
  python scripts/download_data.py --dest /some/dir # then run the pipeline with ACUP_DATA=/some/dir
  python scripts/download_data.py --verify-only    # check an existing copy, download nothing
  python scripts/download_data.py --skip-pose      # everything except the interactive page's body pose
  python scripts/download_data.py --matches 1996435 --skip-pose   # one match only (scripts/quickstart.sh)
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().parent / "data_manifest.json"
CHUNK = 1 << 20


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path, entry):
    return path.exists() and path.stat().st_size == entry["size"] and sha256_of(path) == entry["sha256"]


def fetch(url, path, entry, retries=6):
    """Stream url to path through a .part file and return True if size and sha256 match. Waits 5, 10, 20, 40 and 80 s between the
    attempts, so a network drop of a couple of minutes does not fail the download."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            h, n, t0, last = hashlib.sha256(), 0, time.time(), 0
            req = urllib.request.Request(url, headers={"User-Agent": "acup-download/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                for block in iter(lambda: r.read(CHUNK), b""):
                    f.write(block)
                    h.update(block)
                    n += len(block)
                    if entry["size"] > 50e6 and n - last >= 100e6:
                        last = n
                        rate = n / 1e6 / max(time.time() - t0, 1e-6)
                        print(f"      {n / 1e6:7.0f} / {entry['size'] / 1e6:.0f} MB  {rate:5.1f} MB/s", flush=True)
            if n == entry["size"] and h.hexdigest() == entry["sha256"]:
                tmp.replace(path)
                return True
            print(f"      checksum mismatch on attempt {attempt} ({n} bytes)", flush=True)
        except OSError as e:
            print(f"      attempt {attempt} failed, {e}", flush=True)
        if attempt < retries:
            time.sleep(5 * 2 ** (attempt - 1))
    tmp.unlink(missing_ok=True)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dest", default=str(ROOT / "data"), help="target directory (default data/)")
    ap.add_argument("--skip-pose", action="store_true", help="do not fetch the 1.3 GB body pose archives")
    ap.add_argument("--verify-only", action="store_true", help="check files already in --dest, download nothing")
    ap.add_argument("--matches", default=None, help="comma-separated match ids to fetch (default all 20); the shared files are always fetched")
    a = ap.parse_args()

    man = json.loads(MANIFEST.read_text())
    dest = Path(a.dest).expanduser().resolve()
    files = [(k, v) for k, v in man["files"].items() if not (a.skip_pose and v["source"] == "pose")]
    if a.matches:
        keep = {m.strip() for m in a.matches.split(",") if m.strip()}
        files = [(k, v) for k, v in files if "/" not in k or any(f"/{m}/" in k or f"/{m}." in k for m in keep)]
    total = sum(v["size"] for _, v in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB, into {dest}", flush=True)
    print(f"tracking and events  github.com/{man['github_repo']} @ {man['github_commit'][:12]}", flush=True)
    if not a.skip_pose:
        print(f"body pose            huggingface.co/datasets/{man['hf_dataset']} @ {man['hf_revision'][:12]}", flush=True)

    bad, t_all, done = [], time.time(), 0
    for k, (rel, entry) in enumerate(files, 1):
        path = dest / rel
        tag = f"[{k:2d}/{len(files)}] {rel}"
        if is_valid(path, entry):
            print(f"{tag}  ok", flush=True)
        elif a.verify_only:
            print(f"{tag}  {'MISSING' if not path.exists() else 'WRONG CHECKSUM'}", flush=True)
            bad.append(rel)
        else:
            if entry["source"] == "pose":
                url = man["hf_url"].format(revision=man["hf_revision"], path=entry["path"])
            else:   # small files come from raw, Git LFS files (tracking) from the media host
                key = "github_lfs_url" if entry["source"] == "github_lfs" else "github_url"
                url = man[key].format(commit=man["github_commit"], path=entry["path"])
            print(f"{tag}  downloading {entry['size'] / 1e6:.1f} MB", flush=True)
            if not fetch(url, path, entry):
                bad.append(rel)
            time.sleep(1)
        done += entry["size"]
        el = time.time() - t_all
        if el > 30 and not a.verify_only:
            print(f"      {done / total:5.1%} of bytes handled, {el / 60:.1f} min elapsed", flush=True)

    if bad:
        more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
        print(f"\n{len(bad)} file(s) failed: " + ", ".join(bad[:5]) + more, flush=True)
        sys.exit(1)
    print(f"\nall {len(files)} files verified in {(time.time() - t_all) / 60:.1f} min", flush=True)
    if dest != (ROOT / "data").resolve():
        print(f"run the pipeline with ACUP_DATA={dest}", flush=True)


if __name__ == "__main__":
    main()
