"""Build the public Pygbag site using the local calibration."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "Map_Tool"
WEB = ROOT / "web"
MODEL = ROOT / "model"
SCRIPTS = ("main.py", "map_hypercube.py", "Three_States.py", "regional_demand.py")
ICONS = ("map.png", "tracts.png", "joint.png", "fire.png", "med.png", "start.png",
        "stpaul.jpg", "clear-icon.png", "switch.png", "uti.png")
PUBLIC_FILES = {"index.html", "favicon.png", "map_tool.apk", "map_tool.tar.gz",
                "map-model.js", "map-model.wasm", "interface.mp4", ".nojekyll"}


def compile_model(work, destination):
    calibration = run_path(str(MODEL / "calibration.py"))
    (work / "map_parameters.h").write_text(calibration["wasm_header"](), encoding="ascii")
    with (MODEL / "demand.json").open(encoding="utf-8") as source:
        data = json.load(source)
    weights = [data["ems"], data["fire"]]
    tracts = len(weights[0])
    if not tracts or any(len(row) != tracts or not all(math.isfinite(v) and v > 0 for v in row)
                         for row in weights):
        raise ValueError("Each service needs one positive demand weight per tract.")
    rows = ["{" + ", ".join(float(v).hex() for v in row) + "}" for row in weights]
    (work / "calibration.h").write_text(
        f"#define TRACTS {tracts}\nstatic const double demand[2][TRACTS] = {{\n"
        + ",\n".join(rows) + "\n};\n", encoding="ascii")
    exports = ("tract_count", "dispatch_values", "mean_response", "offered_load", "travel_times",
               "response_times", "__heap_base")
    subprocess.run([
        sys.executable, "-m", "ziglang", "cc", "-target", "wasm32-freestanding",
        "-O2", "-ffreestanding", "-fno-builtin", "-fno-math-errno", "-ffp-contract=off", "-nostdlib",
        "-Wl,--no-entry", "-Wl,--export-memory", "-Wl,--strip-all",
        *(f"-Wl,--export={name}" for name in exports),
        "-I", str(work), str(MODEL / "demand.c"), str(MODEL / "travel_time.c"), "-o", str(destination)
    ], check=True)
    return weights, calibration["PRIVATE_VALUES"]


def package_app(work):
    app = work / "Map_Tool"
    sources = [Path(name) for name in SCRIPTS]
    sources.extend(Path("figures") / name for name in ICONS)
    sources.extend(path.relative_to(MAP) for path in (MAP / "tracts").glob("*.png"))
    for name in sources:
        (app / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(MAP / name, app / name)
    subprocess.run([
        sys.executable, "-B", "-m", "pygbag", "--build", "--no_opt",
        "--template", str(WEB / "pygbag.tmpl"), "--icon", str(WEB / "favicon.png"), str(app)
    ], check=True, cwd=work)
    return app / "build" / "web", {"assets/" + name.as_posix() for name in sources}


def check_public_files(site, expected_members, weights, private_values):
    if {p.name for p in site.iterdir()} != PUBLIC_FILES:
        raise ValueError("Unexpected files in the Pages artifact.")
    with zipfile.ZipFile(site / "map_tool.apk") as apk, tarfile.open(site / "map_tool.tar.gz") as tar:
        apk_files = {i.filename: i for i in apk.infolist() if not i.is_dir()}
        tar_files = {i.name: i for i in tar if i.isfile()}
        if set(apk_files) != expected_members or set(tar_files) != expected_members:
            raise ValueError("The browser archives do not match the map asset list.")
        public_text = [(site / name).read_bytes() for name in ("index.html", "map-model.js")]
        for name in expected_members:
            contents = apk.read(apk_files[name])
            if contents != tar.extractfile(tar_files[name]).read():
                raise ValueError(f"The two browser archives disagree on {name}.")
            if name.endswith(".py"):
                public_text.append(contents)
    numbers = {float(token) for token in re.findall(rb"\d+\.\d+(?:[eE][-+]?\d+)?", b"\n".join(public_text))}
    if any(set(row).issubset(numbers) for row in weights):
        raise ValueError("A private demand table appears in the public text.")
    if numbers.intersection(private_values):
        raise ValueError("A private calibration value appears in the public text.")
    if (site / "map-model.wasm").read_bytes()[:8] != b"\0asm\x01\0\0\0":
        raise ValueError("Expected a compiled WebAssembly module.")


def build(output):
    with tempfile.TemporaryDirectory(prefix="map-pages-") as temp:
        work = Path(temp)
        site, members = package_app(work)
        weights, private_values = compile_model(work, site / "map-model.wasm")
        shutil.copyfile(WEB / "map-model.js", site / "map-model.js")
        shutil.copyfile(ROOT / "Interactive_Interface" / "interface.mp4", site / "interface.mp4")
        (site / ".nojekyll").touch()

        # Refresh the browser shell and both archives together when the deployment changes.
        digest = hashlib.sha256()
        for name in ("map_tool.tar.gz", "map-model.wasm", "map-model.js"):
            digest.update((site / name).read_bytes())
        version = digest.hexdigest()[:16]
        index = site / "index.html"
        html = index.read_text(encoding="utf-8")
        for name in ("map_tool.apk", "map_tool.tar.gz", "map-model.js"):
            if f'"{name}"' not in html:
                raise ValueError(f"The Pygbag shell is missing {name}.")
            html = html.replace(f'"{name}"', f'"{name}?v={version}"')
        index.write_text(html, encoding="utf-8")
        check_public_files(site, members, weights, private_values)

        output.mkdir(parents=True, exist_ok=True)
        extra = {p.name for p in output.iterdir()} - PUBLIC_FILES
        if extra:
            raise ValueError(f"Choose a separate site directory. Extra files in {output}: {sorted(extra)}")
        # Write the entry page last. A failed build never publishes unverified archives.
        for name in [*sorted(PUBLIC_FILES - {"index.html"}), "index.html"]:
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as staged:
                staged_path = Path(staged.name)
            try:
                shutil.copyfile(site / name, staged_path)
                staged_path.chmod(0o644)
                staged_path.replace(output / name)
            finally:
                staged_path.unlink(missing_ok=True)
    print(f"Public map and video ready in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MAP / "build" / "web")
    build(parser.parse_args().output.resolve())
