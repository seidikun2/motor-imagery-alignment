"""Launch the modular comparison on CPU, with an isolated optional model environment."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    if not Path("src/mi_alignment").is_dir():
        raise SystemExit("Run from the motor-imagery-alignment repository.")
    os.umask(0o077)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if not shutil.which("uv"):
        raise SystemExit("The study uses uv. See the project README.")
    # Keep the optional stack independent of both local project environments.
    runtime = ["uv", "run", "--locked", "--python", "3.12"]
    args = sys.argv[1:]
    mode = (
        args.pop(0)
        if args
        and args[0]
        in ("--study", "--learning", "--validation", "--calibration", "--trajectory")
        else "--study"
    )
    module = "mi_alignment.comparison" + (".learning" if mode == "--learning" else "")
    target = ["scripts/validation"] if mode == "--validation" else ["-m", module]
    if mode == "--calibration":
        target = ["scripts/validation", "--calibration"]
    if mode == "--trajectory":
        target = ["scripts/trajectory"]
    opts = []
    requested = args[args.index("--models") + 1 :] if "--models" in args else None
    if not {"--help", "-h"}.intersection(args) and (
        requested is None
        or {"eegnex", "conformer", "cbramod", "eegnet"}.intersection(requested)
    ):
        opts = [
            "--isolated",
            "--with",
            "braindecode==2.1.0",
            "--with",
            "huggingface-hub==2.8.0",
            "--with",
            "safetensors==0.8.0",
        ]
        for package in ("torch", "torchaudio"):
            spec = package + "==2.10.0"
            if sys.platform == "linux" and os.uname().machine == "x86_64":
                spec = (
                    package
                    + "@https://download.pytorch.org/whl/cpu/"
                    + package
                    + "-2.10.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
                )
            opts.extend(["--with", spec])
        check = subprocess.run(
            [*runtime, *opts, "python", "-c", "import torch,braindecode"], check=False
        )
        if check.returncode:
            print(
                "Optional environment unavailable. Continuing with the locked dependencies.",
                flush=True,
            )
            opts = []
    inhibit = []
    if (
        shutil.which("systemd-inhibit")
        and not subprocess.run(
            ["systemd-inhibit", "--what=sleep", "true"],
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
    ):
        inhibit = ["systemd-inhibit", "--what=sleep", "--mode=block", "--why=EEG study"]
    else:
        print("Sleep inhibition unavailable. Keep the computer awake.", flush=True)
    command = [
        *inhibit,
        *runtime,
        *opts,
        "python",
        "-u",
        *target,
    ]
    raise SystemExit(subprocess.call([*command, *args]))


if __name__ == "__main__":
    main()
