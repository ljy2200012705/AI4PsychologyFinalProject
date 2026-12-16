"""Run the three-part offline checks from a clean checkout with Python 3.11."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
P1, P2, P3 = (ROOT / f"AI4PsychologyFinalProject-Part{i}" for i in (1, 2, 3))


def run(cwd, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", *args], cwd=cwd, check=True)


def main():
    for i in (1, 2, 3):
        folder = json.loads((ROOT / f"Part{i}.code-workspace").read_text(encoding="utf-8"))
        if [x["path"] for x in folder["folders"]] != [f"AI4PsychologyFinalProject-Part{i}"]:
            raise ValueError(f"Part{i} workspace points to the wrong folder")

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # Upstream Part2 tests expect Part1 below their project root.
        # Make a minimal fixture layout without changing either snapshot.
        (tmp / "part2").mkdir()
        for path in [*(P2 / "part2").glob("*.py"), P2 / "part2/prompt.txt"]:
            shutil.copyfile(path, tmp / "part2" / path.name)
        for path in [P1 / "handoff.py", *(P1 / "results/final_v3").rglob("turn-*.json")]:
            target = tmp / P1.name / path.relative_to(P1)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        run(tmp, "unittest", "part2.test_state")
        run(P3, "unittest", "discover", "-s", "tests")
        run(P3, "part3.pipeline", "--demo", "--session", str(tmp / "demo"))


if __name__ == "__main__":
    main()
