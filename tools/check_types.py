"""
Check the types, and fail only on errors that are new.

    python tools/check_types.py             compare with the baseline
    python tools/check_types.py --update    accept the current state as the baseline

The program predates type checking and pyright reports several hundred errors in it, most of them
harmless. The baseline records them, so a new one stands out. An error is identified by its file, its
rule and its text, not by its line, which every edit above it would change.

Exit code: 0 without new errors, 1 with new ones, 2 if pyright did not run. Errors that are gone are
reported; --update then takes them out of the baseline, so that they cannot come back unnoticed.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).with_name("type_baseline.json")


def current_errors():
    """{"file | rule | text": [line, ...]} as pyright reports them now"""
    done = subprocess.run([sys.executable, "-m", "pyright", "--outputjson"], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")
    try:
        report = json.loads(done.stdout)
        if not report["summary"]["filesAnalyzed"]:
            raise ValueError("no files were analysed")
    except (ValueError, KeyError) as exc:
        print(f"pyright did not run: {exc}\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        sys.exit(2)
    found = {}
    for entry in report["generalDiagnostics"]:
        if entry["severity"] != "error":
            continue
        file = Path(entry["file"]).relative_to(ROOT).as_posix()
        text = re.sub(r"\s+", " ", entry["message"])
        found.setdefault(f"{file} | {entry.get('rule', '')} | {text}", []).append(
            entry["range"]["start"]["line"] + 1)
    return found


def main():
    parser = argparse.ArgumentParser(description="Fail on type errors that are not in the baseline.")
    parser.add_argument("--update", action="store_true", help="accept the current state")
    options = parser.parse_args()
    found = current_errors()
    counts = Counter({key: len(lines) for key, lines in found.items()})
    if options.update:
        BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=1, ensure_ascii=False)
                            + "\n", encoding="utf-8", newline="\n")
        print(f"baseline: {counts.total()} errors")
        return 0
    known = Counter(json.loads(BASELINE.read_text(encoding="utf-8")))
    new, gone = counts - known, known - counts
    for key in sorted(new):
        file, rule, text = key.split(" | ", 2)
        print(f"NEW  {file}:{','.join(map(str, found[key]))}  {rule}: {text}")
    print(f"{counts.total()} type errors, {new.total()} new, {gone.total()} gone since the baseline"
          + (" -- run with --update to keep it that way" if gone and not new else ""))
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
