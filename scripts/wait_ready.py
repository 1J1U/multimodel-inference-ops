"""Block until the gateway reports all backends ready (or time out)."""
import sys
import time

import httpx

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/readyz"
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 1200
t0, last = time.time(), None
while time.time() - t0 < timeout:
    try:
        r = httpx.get(url, timeout=5)
        last = r.json()
        if r.status_code == 200:
            print(f"ready after {time.time() - t0:.0f}s: {last['checks']}")
            sys.exit(0)
    except (httpx.HTTPError, ValueError) as e:
        last = repr(e)
    print(f"waiting... {last}", flush=True)
    time.sleep(5)
print(f"not ready after {timeout}s: {last}")
sys.exit(1)
