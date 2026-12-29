"""Build the static recognition app. No network requests or Python ML packages required."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORT_VERSION = "1.22.0"
RUNTIME = (
    "ort.webgpu.min.mjs",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
)
MODEL_HASHES = {
    "4_v6-0301.onnx": "fbd895d40ab81b41b8188f881866485678b7871775821aa50cfe74004a1dc796",
    "nano_v3-0319.onnx": "da66ba9809f15127f8ae729b1755e42ee61c100c4f9979ce0ef13602ac471298",
}
# Never publish the working tree, model directory or node_modules wholesale.
SHELL = (
    "index.html",
    "style.css",
    "app.js",
    "handoff.js",
    "offline.js",
    "inference.js",
    "inference-worker.js",
    "vision.js",
    "manifest.webmanifest",
    "icon.svg",
    "icon-192.png",
    "icon-512.png",
    "apple-touch-icon.png",
    "example.webp",
    "notices.txt",
    "third-party.txt",
)


def runtime_dir():
    path = ROOT / "node_modules/onnxruntime-web"
    if not path.is_dir():
        raise SystemExit("请先在项目根目录运行 npm ci，安装 ONNX Runtime Web。")
    package = json.loads((path / "package.json").read_text(encoding="utf-8"))
    if package["version"] != ORT_VERSION:
        raise SystemExit(f"需要 onnxruntime-web {ORT_VERSION}，请运行 npm ci。")
    return path / "dist"


def build(output):
    web = ROOT / "web"
    runtime = runtime_dir()
    pack = {f"runtime/{name}": runtime / name for name in RUNTIME}
    pack.update({f"models/{name}": ROOT / "data/models/theone1006" / name for name in MODEL_HASHES})
    shell = {name: web / name for name in SHELL}
    shell["board_state.js"] = ROOT / "scripts/board_state.js"
    sources = {**shell, **pack}
    template = (web / "sw.js").read_text(encoding="utf-8")
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit("缺少构建文件：\n" + "\n".join(missing))

    # Refuse to mix private or stale files into the deployable directory.
    allowed = {*sources, "sw.js"}
    if output.exists():
        for path in output.rglob("*"):
            if path.is_symlink() or (
                path.is_file() and path.relative_to(output).as_posix() not in allowed
            ):
                raise SystemExit(f"输出目录含其他文件，请改用空目录：{path}")
    copies = {}
    files = {}
    for name, path in sources.items():
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if name.startswith("models/") and digest != MODEL_HASHES[path.name]:
            raise SystemExit(f"模型 SHA-256 与评估基线不符：{path.name}")
        files[name] = {"size": len(content), "sha256": digest}
        copies[name] = content
    total = sum(files[name]["size"] for name in pack)
    manifest = json.dumps(
        {"files": files, "pack": list(pack)}, separators=(",", ":"), sort_keys=True
    )
    version = hashlib.sha256((template + manifest).encode()).hexdigest()[:20]
    worker = f"const VERSION = '{version}';\nconst RELEASE = {manifest};\n{template}"
    for name, content in copies.items():
        dest = output / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(content)
    (output / "sw.js").write_bytes(worker.encode())
    print(f"cchlink {version} | {len(shell)} shell files | {total:,} model pack bytes | {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    build(parser.parse_args().output)
