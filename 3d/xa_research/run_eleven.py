"""Series 11. Default to the offline aggregate audit, never open local medical files."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="audit",
                        choices=["audit", "report", "tests", "phantom", "demo", "torch-test"])
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O so validation checks remain enabled.")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "HF_HUB_OFFLINE", "PYTHONDONTWRITEBYTECODE"):
        env[key] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    def run(name, *flags):
        print("Running", name, *flags, flush=True)
        subprocess.run([sys.executable, "-s", "-B", str(SRC / (name + ".py")), *flags],
                       check=True, cwd=ROOT, env=env)

    if args.stage in ("tests", "audit"):
        run("eleven_report", "--check")
    if args.stage in ("report", "demo"):
        run("eleven_report")
    if args.stage == "tests":
        run("transport11", "--test")
        run("branches11", "--test")
        run("field11_data", "--test")
        run("field11_eval", "--test")
    if args.stage == "phantom":
        run("layers11", "synthetic")
        run("transport11", "--metrics-only")
        run("eleven_report", "--compare-phantom")
    if args.stage == "torch-test":
        run("field11_train", "--test", "--cpu")
    if args.stage == "demo":
        run("demo")
        run("build_demo")


if __name__ == "__main__":
    main()
