"""Test all API endpoints for the AI Observability Platform."""

import asyncio
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx

API_BASE = "http://127.0.0.1:8000"
RESULTS = []


async def test_endpoint(method: str, path: str, params: dict = None, expected_status: int = 200):
    """Test an individual endpoint."""
    url = f"{API_BASE}{path}"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if method == "GET":
                resp = await client.get(url, params=params)
            elif method == "POST":
                resp = await client.post(url)
            else:
                print(f"  SKIP: Unknown method {method}")
                return

        status = "PASS" if resp.status_code == expected_status else "FAIL"
        body_preview = resp.text[:300] if resp.text else "(empty)"
        RESULTS.append((status, method, path, resp.status_code))
        print(f"  [{status}] {method} {path} -> {resp.status_code} (expected {expected_status})")
        if status == "FAIL":
            print(f"    Response: {body_preview}")
        else:
            # For successful responses, print a summary
            try:
                data = resp.json()
                if isinstance(data, list):
                    print(f"    Returned list with {len(data)} items")
                elif isinstance(data, dict):
                    print(f"    Keys: {list(data.keys())}")
            except Exception:
                print(f"    Body: {body_preview}")
    except httpx.ConnectError:
        RESULTS.append(("FAIL", method, path, "CONN_ERR"))
        print(f"  [FAIL] {method} {path} -> Connection refused (server not running?)")
    except Exception as exc:
        RESULTS.append(("FAIL", method, path, str(exc)[:50]))
        print(f"  [FAIL] {method} {path} -> Exception: {exc}")


async def main():
    print("=" * 70)
    print("AI Observability Platform - Endpoint Test Suite")
    print("=" * 70)

    # 1. Health Check
    print("\n--- Health Check ---")
    await test_endpoint("GET", "/health")

    # 2. Schema Registry
    print("\n--- Schema Registry ---")
    await test_endpoint("GET", "/api/v1/schemas/traces")
    await test_endpoint("GET", "/api/v1/schemas/nodes")

    # 3. Threads
    print("\n--- Threads ---")
    await test_endpoint("GET", "/api/v1/threads")
    await test_endpoint("GET", "/api/v1/threads", params={"limit": 5})
    await test_endpoint("GET", "/api/v1/threads", params={"status": "analyzed"})
    await test_endpoint("GET", "/api/v1/threads", params={"trace_schema_id": "intent_router"})
    # Get a specific thread (expect 404 if no data)
    await test_endpoint("GET", "/api/v1/threads/nonexistent_id", expected_status=404)

    # 4. Thread sub-resources
    print("\n--- Thread Sub-Resources ---")
    await test_endpoint("GET", "/api/v1/threads/nonexistent_id/nodes", expected_status=404)
    await test_endpoint("GET", "/api/v1/threads/nonexistent_id/turns", expected_status=404)

    # 5. Metrics
    print("\n--- Metrics ---")
    await test_endpoint("GET", "/api/v1/metrics/summary")
    await test_endpoint("GET", "/api/v1/metrics/nonexistent_id", expected_status=404)

    # 6. Reports
    print("\n--- Reports ---")
    await test_endpoint("GET", "/api/v1/reports/latest", expected_status=404)  # May be 404 if no reports generated
    await test_endpoint("GET", "/api/v1/reports/engineering", expected_status=404)
    await test_endpoint("GET", "/api/v1/reports/product", expected_status=404)
    await test_endpoint("GET", "/api/v1/reports/trends", expected_status=404)

    # 7. Analysis
    print("\n--- Analysis ---")
    await test_endpoint("GET", "/api/v1/analysis/nonexistent_id", expected_status=404)

    # 8. Traces
    print("\n--- Traces ---")
    await test_endpoint("GET", "/api/v1/traces")
    await test_endpoint("GET", "/api/v1/traces/nonexistent_id", expected_status=404)

    # Now let's check if there are existing threads and test with real IDs
    print("\n--- Testing with real data (if available) ---")
    async with httpx.AsyncClient(base_url=API_BASE, timeout=30.0) as client:
        try:
            resp = await client.get("/api/v1/threads", params={"limit": 1})
            if resp.status_code == 200:
                threads = resp.json()
                if threads and isinstance(threads, list) and len(threads) > 0:
                    thread_id = threads[0].get("thread_id")
                    print(f"  Found thread: {thread_id}")
                    await test_endpoint("GET", f"/api/v1/threads/{thread_id}")
                    await test_endpoint("GET", f"/api/v1/threads/{thread_id}/nodes")
                    await test_endpoint("GET", f"/api/v1/threads/{thread_id}/turns")
                    await test_endpoint("GET", f"/api/v1/metrics/{thread_id}")
                    await test_endpoint("GET", f"/api/v1/analysis/{thread_id}")
                else:
                    print("  No threads found in DB. Will trigger batch job.")
            else:
                print(f"  Could not fetch threads: {resp.status_code}")
        except Exception as exc:
            print(f"  Error checking real data: {exc}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    passed = sum(1 for r in RESULTS if r[0] == "PASS")
    failed = sum(1 for r in RESULTS if r[0] == "FAIL")
    print(f"  PASSED: {passed}")
    print(f"  FAILED: {failed}")
    print(f"  TOTAL:  {len(RESULTS)}")
    if failed:
        print("\n  Failed endpoints:")
        for r in RESULTS:
            if r[0] == "FAIL":
                print(f"    {r[1]} {r[2]} -> {r[3]}")


if __name__ == "__main__":
    asyncio.run(main())
