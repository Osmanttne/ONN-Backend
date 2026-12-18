"""Static check: bench_server.py serves every endpoint onn_server.py (v1) serves.

No server, no hardware. Run after any change to onn_server.py:

    py -3.10 tests/test_v1_parity.py

Reads the route strings out of onn_server.py's handler and compares them with
bench_server.V1_GET / V1_POST, then checks that bench_server's own handler
code actually handles each of those paths.
"""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def routes(src, method):
    """Paths compared against self.path inside do_<method> of a handler."""
    m = re.search(rf"def do_{method}\(self\):(.*?)(?=\n        def |\Z)", src, re.S)
    return set(re.findall(r'self\.path == "(/[a-z_]+)"', m.group(1))) if m else set()


v1_src = open(os.path.join(ROOT, "onn_server.py"), encoding="utf-8").read()
v2_src = open(os.path.join(ROOT, "bench_server.py"), encoding="utf-8").read()
v1_get, v1_post = routes(v1_src, "GET"), routes(v1_src, "POST")
assert v1_get and v1_post, "could not parse onn_server.py routes"

import bench_server  # noqa: E402  (imports onn_server too, but connects nothing)

missing_get = v1_get - set(bench_server.V1_GET)
missing_post = v1_post - set(bench_server.V1_POST)
assert not missing_get, f"bench_server lacks v1 GET routes: {sorted(missing_get)}"
assert not missing_post, f"bench_server lacks v1 POST routes: {sorted(missing_post)}"
print(f"PASS  v1 GET {sorted(v1_get)} and POST {sorted(v1_post)} all declared in bench_server")

handled = set(re.findall(r'self\.path == "(/[a-z_]+)"', v2_src))
unhandled = (v1_get | v1_post) - handled
assert not unhandled, f"declared but never handled in bench_server: {sorted(unhandled)}"
print("PASS  every v1 route has a handler branch in bench_server")
print("\nV1 PARITY OK")
