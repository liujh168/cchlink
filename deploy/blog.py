"""Preview, publish or roll back the two additions to the existing chess landing page."""

import argparse
import difflib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://www.liujh168.com"
APP = "https://cchlink.liujh168.com/"
PAGE = ORIGIN + "/index.php/cavalier/"
API = ORIGIN + "/wp-json/wp/v2/pages/60"
BACKUPS = ROOT / "output" / "blog-backup"
BUTTON = (
    '<a style="background:#664621;color:#fff;font-weight:700;text-align:center;'
    'padding:.55em .9em;text-decoration:none;box-shadow:none;border-radius:4px" '
    f'href="{APP}">打开橘中识局</a>'
)
GUIDE = (
    '<p style="margin:.85em 0 0;font-size:.95em"><strong>橘中识局 · 棋盘识别</strong>'
    "　拍下棋盘或导入截图，核对棋子，选好「红方走」或「黑方走」，"
    "就能带着这个局面进入棋桌或问谱，也可以复制 FEN。"
    "图片留在本机，下载识别包后可离线识别。棋桌和问谱仍需原有的访问凭据。</p>"
)
BUTTONS = re.compile(
    r'<a\b[^>]*href="https://jqxq\.liujh168\.com/"[^>]*>打开潇湘棋士</a>\s*'
    r'<a\b[^>]*href="https://jqxq\.liujh168\.com/wenpu/"[^>]*>打开橘中问谱</a>'
    r"(?P<close>\s*</div>)"
)


def update(raw):
    """Keep pre-existing blocks and whitespace verbatim. Fail closed on a changed hero."""
    if APP in raw:
        if raw.count(APP) == 1 and BUTTON in raw and GUIDE in raw:
            return raw
        raise ValueError("Existing recognition link changed. Review the page before updating.")
    matches = list(BUTTONS.finditer(raw))
    if len(matches) != 1 or GUIDE in raw:
        raise ValueError("Expected one adjacent pair of chess links. Inspect current content.")
    match = matches[0]
    newline = "\r\n" if "\r\n" in raw else "\n"
    return (
        raw[: match.start("close")]
        + newline
        + BUTTON
        + match.group("close")
        + newline
        + GUIDE
        + raw[match.end() :]
    )


def check_page(data):
    if (
        data["id"] != 60
        or data["link"] != PAGE
        or data["slug"] != "cavalier"
        or data["status"] != "publish"
        or data["title"]["raw"] != "潇湘棋士"
    ):
        raise ValueError("Unexpected WordPress page. Check its identity, title and status.")
    return data


def connect():
    import requests
    from dotenv import dotenv_values

    env = Path(os.environ.get("CCHLINK_WP_ENV", ROOT.parent / "WpAutoPub" / ".env"))
    site = dotenv_values(env, interpolate=False)
    if (site.get("WP_URL") or "").rstrip("/") != ORIGIN:
        raise ValueError("Expected the configured WordPress origin for this site.")
    session = requests.Session()
    session.auth = (site["WP_USER"], site["WP_APP_PASSWORD"])
    return session


def request(session, method="GET", **kwargs):
    result = session.request(method, API, timeout=(10, 40), allow_redirects=False, **kwargs)
    if not 200 <= result.status_code < 300:
        raise SystemExit(f"WordPress {method}: HTTP {result.status_code}. Recheck before retrying.")
    return result.json()


def read(session):
    return check_page(
        request(
            session,
            params={
                "context": "edit",
                "_fields": "id,slug,link,status,title,content,modified_gmt",
            },
        )
    )


def check_live():
    import requests

    for name in ("index.html", "sw.js"):
        url = APP if name == "index.html" else APP + name
        r = requests.get(url, timeout=(10, 30), allow_redirects=False)
        if r.status_code != 200 or r.content != (ROOT / "dist" / name).read_bytes():
            raise ValueError("Verify the release at cchlink.liujh168.com before linking it.")


def backup(page):
    BACKUPS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = BACKUPS / f"cavalier-{stamp}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(page, f, ensure_ascii=False, indent=2)
    print("Backup:", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--source", type=Path, help="Local preview using an HTML file")
    action.add_argument("--publish", action="store_true", help="Insert button and description")
    action.add_argument("--restore", type=Path, metavar="BACKUP", help="Undo just this update")
    args = parser.parse_args()
    if args.source:
        before = args.source.read_text(encoding="utf-8")
    else:
        session = connect()
        page = read(session)
        before = page["content"]["raw"]
        print("Page:", PAGE, "last edit:", page["modified_gmt"])
    if args.restore:
        original = check_page(json.loads(args.restore.read_text(encoding="utf-8")))
        after = original["content"]["raw"]
        if before != after and (APP in after or update(after) != before):
            raise ValueError("Later edits detected. Refusing to overwrite them.")
    else:
        after = update(before)
    if before == after:
        print("No changes required.")
        return
    print(
        "\n".join(
            difflib.unified_diff(
                before.splitlines(), after.splitlines(), "current", "planned", n=0, lineterm=""
            )
        )
    )
    if not (args.publish or args.restore):
        return
    if args.publish:
        check_live()
    backup(page)
    last = read(session)
    if last["modified_gmt"] != page["modified_gmt"] or last["content"]["raw"] != before:
        raise ValueError("Page changed after preview. Read the page again.")
    request(session, "POST", json={"content": after})
    if read(session)["content"]["raw"] != after:
        raise ValueError("WordPress saved different content. Inspect the live page and backup.")
    print("Verified:", PAGE)


if __name__ == "__main__":
    main()
