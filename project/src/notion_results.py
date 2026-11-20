"""Append one managed result section to the specified Notion page.

The ChatGPT Notion connection is not a shell credential. Read a user-provided
NOTION_TOKEN only from the environment; never serialize it into run artifacts.
"""
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PAGE_ID = "40a1ae7d8511807aa110f5dc392f5155"
API_VERSION = "2022-06-28"  # Versioned block/page endpoints; no database API used.


def request(method, path, body=None):
    token = os.environ.get("NOTION_TOKEN")
    if not token:
        raise RuntimeError("Set NOTION_TOKEN and grant that Notion connection access to the result page. See docs/reexperiment_run.md.")
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {"Authorization": f"Bearer {token}", "Notion-Version": API_VERSION, "Content-Type": "application/json"}
    for attempt in range(5):
        try:
            with urlopen(Request(f"https://api.notion.com/v1/{path}", data=data, headers=headers, method=method), timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 429 and attempt < 4:
                time.sleep(min(float(exc.headers.get("Retry-After", "2")), 10))
                continue
            # Do not print request headers or credentials.
            raise RuntimeError(f"Notion HTTP {exc.code}: check token, page access and connection capabilities") from None
    raise RuntimeError("Notion rate limit retry exhausted")


def check_access():
    request("GET", f"pages/{PAGE_ID}")


def rich(text):
    text = str(text)
    return [{"type": "text", "text": {"content": text[i:i + 1800]}} for i in range(0, len(text), 1800)] or [
        {"type": "text", "text": {"content": " "}}]


def block(kind, text):
    return {"object": "block", "type": kind, kind: {"rich_text": rich(text)}}


def markdown_blocks(text):
    """Convert the report's controlled headings/paragraphs/tables to native blocks."""
    lines = text.splitlines()
    result, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].startswith("| "):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append({"object": "block", "type": "table_row", "table_row": {"cells": [rich(c) for c in cells]}})
                i += 1
            result.append({"object": "block", "type": "table", "table": {
                "table_width": len(rows[0]["table_row"]["cells"]), "has_column_header": True,
                "has_row_header": False, "children": rows}})
            continue
        if line.startswith("# "):
            result.append(block("heading_1", line[2:]))
        elif line.startswith("## "):
            result.append(block("heading_2", line[3:]))
        elif line.startswith("- "):
            result.append(block("bulleted_list_item", line[2:]))
        else:
            result.append(block("paragraph", line))
        i += 1
    return result


def children(block_id):
    from urllib.parse import urlencode
    output, cursor = [], None
    while True:
        params = {"page_size": 100}
        if cursor:
            params["start_cursor"] = cursor
        response = request("GET", f"blocks/{block_id}/children?{urlencode(params)}")
        output.extend(response["results"])
        if not response.get("has_more"):
            return output
        cursor = response["next_cursor"]


def plain(item):
    data = item.get(item["type"], {})
    return "".join(r.get("plain_text", r.get("text", {}).get("content", "")) for r in data.get("rich_text", []))


def publish(output):
    from src.module.common import write_json
    output = Path(output)
    report = output / "notion_report.md"
    text = report.read_text(encoding="utf-8")
    checksum = hashlib.sha256(text.encode()).hexdigest()
    receipt = output / "notion_publish_receipt.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved.get("report_sha256") == checksum and saved.get("complete"):
            print(f"Already published: https://app.notion.com/p/{PAGE_ID}", flush=True)
            return
    # Stable remote markers allow recovery after process/network interruption.
    title = f"재실험 결과 [{checksum[:16]}]"
    container = next((b for b in children(PAGE_ID) if b["type"] == "toggle" and plain(b) == title), None)
    if container is None:
        response = request("PATCH", f"blocks/{PAGE_ID}/children", {"children": [block("toggle", title)]})
        container = response["results"][0]
    container_id = container["id"]
    blocks = markdown_blocks(text)
    # Each chunk is stored under its own toggle. A completed chunk is not sent
    # again on retry; unrelated page blocks and prior reports are preserved.
    for index, start in enumerate(range(0, len(blocks), 10)):
        chunk_title = f"결과 {index + 1} [{checksum[:16]}:{index}]"
        existing = next((b for b in children(container_id) if b["type"] == "toggle" and plain(b) == chunk_title), None)
        if existing:
            continue
        chunk = block("toggle", chunk_title)
        chunk["toggle"]["children"] = blocks[start:start + 10]
        request("PATCH", f"blocks/{container_id}/children", {"children": [chunk]})
        time.sleep(.35)
    write_json(receipt, {"page_id": PAGE_ID, "container_id": container_id, "report_sha256": checksum, "complete": True})
    print(f"Published: https://app.notion.com/p/{PAGE_ID}", flush=True)
