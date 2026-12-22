"""SHA-256 checksums of the published files. No option: write MANIFEST.json from the files git would publish; --check: compare."""
import hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; SKIP = {"MANIFEST.json", "README.md", "LICENSE", "CITATION.cff", ".gitignore", ".gitattributes"}
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if "--check" in sys.argv:
    M = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf8")); bad = [p for p, h in M.items() if not (ROOT / p).exists() or sha(p) != h]
    for p in bad: print("missing or changed:", p)
    print(f"{len(M)} files checked, {len(bad)} missing or changed"); sys.exit(bool(bad))
out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf8")
files = sorted(p for p in out.split("\0") if p and p not in SKIP and (ROOT / p).exists())
(ROOT / "MANIFEST.json").write_text(json.dumps({p: sha(p) for p in files}, indent=1) + "\n", encoding="utf8", newline="\n"); print(len(files), "files in MANIFEST.json")
