import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import requests


class PublicHTTP:
    """Unauthenticated public requests only; never consult PandaScore credentials."""
    def __init__(self, session=None, sleep=time.sleep):
        self.session = session or requests.Session()
        self.sleep = sleep

    def get(self, url, **kwargs):
        if not url.startswith("https://"):
            raise ValueError("Public demo URLs must use HTTPS")
        for attempt in range(5):
            self.sleep(.15)
            try:
                response = self.session.get(url, timeout=(10, 60), **kwargs)
            except requests.RequestException:
                if attempt == 4:
                    raise RuntimeError("Public source network retries exhausted") from None
                self.sleep(2**attempt)
                continue
            if response.status_code in {429, 500, 502, 503, 504}:
                retry = response.headers.get("Retry-After", str(2**attempt))
                try:
                    delay = float(retry)
                except ValueError:
                    delay = (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds()
                response.close()
                if attempt == 4 or delay > 60:
                    raise RuntimeError("Public source rate/server limit; retry later")
                self.sleep(max(0, delay))
                continue
            if response.status_code >= 400:
                code = response.status_code
                response.close()
                raise RuntimeError(f"Public source HTTP {code}; no access bypass attempted")
            return response


def small_bytes(http, url, limit=2_000_000):
    with http.get(url, stream=True) as response:
        result = bytearray()
        for chunk in response.iter_content(64 * 1024):
            result.extend(chunk)
            if len(result) > limit:
                raise ValueError("Metadata exceeds byte budget")
        return bytes(result)
