"""Check a cchlink static build. Network operations always require an explicit action."""

import argparse
import hashlib
import io
import json
import re
import secrets
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
DIST = DEPLOY.parent / "dist"
HOST = "root@www.liujh168.com"
SITE = "/var/www/cchlink"
EXTENSIONS = {
    ".html",
    ".txt",
    ".css",
    ".js",
    ".mjs",
    ".webmanifest",
    ".json",
    ".wasm",
    ".onnx",
    ".svg",
    ".ico",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".woff2",
}


def run_remote(command, body=b""):
    options = [
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "UpdateHostKeys=no",
        "ConnectTimeout=15",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "PasswordAuthentication=no",
        "KbdInteractiveAuthentication=no",
    ]
    subprocess.run(
        ["ssh", "-T", *[v for o in options for v in ("-o", o)], HOST, command],
        input=body,
        check=True,
        timeout=480,
    )


def add(archive, path, body):
    info = tarfile.TarInfo(path)
    info.mode = 0o600
    info.mtime = int(datetime.now(timezone.utc).timestamp())
    info.size = len(body)
    archive.addfile(info, io.BytesIO(body))


def build_bundle():
    if not DIST.is_dir() or DIST.resolve() != DIST:
        raise SystemExit("Expected local dist/ from scripts/build_web.py")
    stream = io.BytesIO()
    hashes = {}
    manifest = None
    with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=2) as archive:
        for path in sorted(DIST.rglob("*")):
            name = path.relative_to(DIST).as_posix()
            if (
                path.is_symlink()
                or path.resolve() != path
                or not re.fullmatch(
                    r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*"
                    r"(?:/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)*",
                    name,
                )
            ):
                raise SystemExit(f"Unexpected path in build: {name}")
            if path.is_dir():
                continue
            if not path.is_file() or path.suffix not in EXTENSIONS:
                raise SystemExit(f"Unexpected file in build: {name}")
            body = path.read_bytes()
            hashes[name] = hashlib.sha256(body).hexdigest()
            if name == "sw.js":
                release = re.search(rb"^const RELEASE = (.+);$", body, re.MULTILINE)
                if not release:
                    raise SystemExit("Missing generated service worker manifest")
                manifest = json.loads(release[1])["files"]
            add(archive, "public/" + name, body)
        required = {
            "index.html",
            "sw.js",
            "notices.txt",
            "models/4_v6-0301.onnx",
            "models/nano_v3-0319.onnx",
        }
        if required - hashes.keys() or not any(x.endswith(".wasm") for x in hashes):
            raise SystemExit(f"Missing release files or runtime: {required - hashes.keys()}")
        expected = {name: meta["sha256"] for name, meta in manifest.items()}
        if hashes != {**expected, "sw.js": hashes["sw.js"]}:
            raise SystemExit("dist/ differs from the service worker manifest. Rebuild first.")
        add(archive, "SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in hashes.items()).encode())
        for name in ("activate.sh", "nginx.conf"):
            add(archive, name, (DEPLOY / name).read_bytes().replace(b"\r\n", b"\n"))
    print("Verified public files:", len(hashes), "bundle bytes:", stream.tell(), flush=True)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--rollback", metavar="TAG")
    args = parser.parse_args()
    if args.rollback:
        if not re.fullmatch(r"v[0-9]{14}-[0-9a-f]{8}", args.rollback):
            parser.error("Invalid release tag")
        run_remote(f"cd {SITE}/setup/{args.rollback} && bash activate.sh rollback")
        return
    body = build_bundle()
    if not args.publish:
        return
    tag = datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S-") + secrets.token_hex(4)
    print(f"Uploading {tag} to {HOST}", flush=True)
    digest = hashlib.sha256(body).hexdigest()
    # Keep the incoming archive outside the public path. Remove only the verified staging copy.
    run_remote(
        f"set -eu; umask 077; test ! -L {SITE}; install -d -m755 {SITE}; "
        f"install -d -m700 {SITE}/setup; mkdir {SITE}/setup/{tag}; cd {SITE}/setup/{tag}; "
        f"cat > bundle.tgz; echo '{digest}  bundle.tgz' | sha256sum -c -; "
        "tar -xzf bundle.tgz; unlink bundle.tgz; bash activate.sh",
        body,
    )


if __name__ == "__main__":
    main()
