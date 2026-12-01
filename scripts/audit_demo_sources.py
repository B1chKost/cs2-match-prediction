"""Public metadata audit only: never bulk-download demo payloads."""
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPOS = ["KEDevO/CounterQuant-CS2-Demos", "PriceWang/cs2dem",
         "blanchon/opencs2_dataset_demo", "sneakyzero/cs2-pro-round-economy"]


def main():
    root = Path("data/demo_audit")
    root.mkdir(parents=True, exist_ok=True)
    http = requests.Session()
    http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "sources": []}
    for repo in REPOS:
        entry = {"repo": repo}
        try:
            response = http.get(f"https://huggingface.co/api/datasets/{repo}", timeout=45)
            entry["http_status"] = response.status_code
            response.raise_for_status()
            info = response.json()
            revision = info["sha"]
            entry.update(revision=revision, gated=info.get("gated"), license=(info.get("cardData") or {}).get("license"), last_modified=info.get("lastModified"))
            files = []
            url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"
            for _ in range(100):
                result = http.get(url, timeout=45)
                result.raise_for_status()
                files.extend(item for item in result.json() if item["type"] == "file")
                url = result.links.get("next", {}).get("url")
                if not url:
                    break
            else:
                raise RuntimeError("Audit pagination budget exhausted; inventory incomplete")
            demos = [f for f in files if f["path"].lower().endswith(".dem")]
            entry.update(file_count=len(files), dem_count=len(demos), dem_bytes=sum(f["size"] for f in demos),
                         total_bytes=sum(f["size"] for f in files), inventory_complete=True)
            folder = root / repo.replace("/", "__")
            folder.mkdir(exist_ok=True)
            (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            (folder / "files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
            small = [f for f in files if f["size"] < 2_000_000 and (f["path"].lower().endswith((".csv", ".json", ".md")))]
            # README and at most a few metadata samples, never demos here.
            small.sort(key=lambda f: (f["path"] != "README.md", f["path"]))
            for item in small[:5]:
                payload = http.get(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(item['path'], safe='/')}", timeout=45)
                if payload.ok:
                    (folder / item["path"].replace("/", "__")).write_bytes(payload.content)
            entry["metadata_samples"] = [f["path"] for f in small[:5]]
        except (requests.RequestException, ValueError, KeyError, RuntimeError) as exc:
            entry["error"] = str(exc)
        report["sources"].append(entry)
        (root / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
