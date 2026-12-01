import hashlib
import re
from pathlib import Path

from cs2_predictor.db import utcnow
from .http import PublicHTTP
from .models import DemoSource


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, demo):
    path = Path(path)
    if path.stat().st_size != demo.size_bytes:
        raise ValueError("Demo size mismatch")
    with path.open("rb") as handle:
        if handle.read(8) != b"PBDEMS2\x00":
            raise ValueError("Not a raw Source 2 .dem (archives and HTML are not accepted)")
    digest = sha256(path)
    reference = demo.expected_sha256 or demo.sha256
    if reference and digest != reference:
        raise ValueError("Demo SHA-256 mismatch")
    return digest


def download(session, demo, root="data/demo_pipeline/raw", max_bytes=256 * 1024**2, http=None):
    source = session.get(DemoSource, demo.source_id)
    if not source.downloads_allowed:
        raise ValueError("Source is not approved for downloads; check license/access first")
    if demo.size_bytes > max_bytes:
        raise ValueError("Demo exceeds explicit download byte budget")
    folder = Path(root).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{demo.id}.dem"
    partial = folder / f"{demo.id}.dem.part"
    try:
        if final.exists():
            demo.sha256 = verify(final, demo)
            demo.local_path, demo.status, demo.error = str(final), "downloaded", None
            session.commit()
            return {"status": "already_verified", "path": str(final), "bytes": demo.size_bytes}
        demo.status, demo.error = "downloading", None
        session.commit()
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > demo.size_bytes:
            partial.unlink()
            offset = 0
        if offset < demo.size_bytes:
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with (http or PublicHTTP()).get(demo.url, headers=headers, stream=True) as response:
                if response.status_code == 206:
                    content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not content_range or int(content_range[1]) != offset or int(content_range[3]) != demo.size_bytes:
                        raise ValueError("Invalid Content-Range; refusing unsafe resume")
                    mode = "ab" if offset else "wb"
                elif response.status_code == 200:
                    mode, offset = "wb", 0  # Server ignored Range: safely restart.
                else:
                    raise ValueError("Unexpected download response")
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if offset + len(chunk) > demo.size_bytes:
                            raise ValueError("Response exceeds declared file size")
                        handle.write(chunk)
                        offset += len(chunk)
        demo.sha256 = verify(partial, demo)
        partial.replace(final)
        demo.local_path, demo.status, demo.error = str(final), "downloaded", None
        demo.downloaded_at = utcnow()
        session.commit()
        return {"status": "downloaded", "path": str(final), "bytes": demo.size_bytes, "sha256": demo.sha256}
    except Exception as exc:
        demo.status, demo.error = "failed", str(exc)
        # Truncated files remain resumable; a full invalid payload must restart.
        if partial.exists() and partial.stat().st_size >= demo.size_bytes:
            partial.unlink()
        session.commit()
        raise
