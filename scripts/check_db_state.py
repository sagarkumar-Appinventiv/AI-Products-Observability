"""Check the state of MongoDB collections for data consistency."""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.mongo_client import connect_db, disconnect_db, get_database


async def main():
    await connect_db()
    db = get_database()

    # Count documents in each collection
    collections = ["classified_threads", "analysis_results", "thread_metrics", "reports"]
    for coll_name in collections:
        count = await db[coll_name].count_documents({})
        print(f"  {coll_name}: {count} documents")

    # Check thread statuses
    print("\n--- Thread Status Distribution ---")
    pipeline = [{"$group": {"_id": "$status", "count": {"$sum": 1}}}]
    async for doc in db["classified_threads"].aggregate(pipeline):
        print(f"  status='{doc['_id']}': {doc['count']}")

    # Check trace schema distribution  
    print("\n--- Trace Schema Distribution ---")
    pipeline = [{"$group": {"_id": "$trace_schema_id", "count": {"$sum": 1}}}]
    async for doc in db["classified_threads"].aggregate(pipeline):
        print(f"  schema='{doc['_id']}': {doc['count']}")

    # Check threads with no matching analysis
    print("\n--- Data Consistency ---")
    thread_ids = set()
    async for doc in db["classified_threads"].find({}, {"thread_id": 1}):
        thread_ids.add(doc.get("thread_id"))
    
    analysis_ids = set()
    async for doc in db["analysis_results"].find({}, {"thread_id": 1}):
        analysis_ids.add(doc.get("thread_id"))
    
    metrics_ids = set()
    async for doc in db["thread_metrics"].find({}, {"thread_id": 1}):
        metrics_ids.add(doc.get("thread_id"))

    threads_without_analysis = thread_ids - analysis_ids
    threads_without_metrics = thread_ids - metrics_ids
    
    print(f"  Total threads: {len(thread_ids)}")
    print(f"  Threads with analysis: {len(analysis_ids)}")
    print(f"  Threads with metrics: {len(metrics_ids)}")
    print(f"  Threads missing analysis: {len(threads_without_analysis)}")
    print(f"  Threads missing metrics: {len(threads_without_metrics)}")
    
    if threads_without_analysis:
        print(f"\n  Sample threads missing analysis (first 5):")
        for tid in list(threads_without_analysis)[:5]:
            # Get the status of this thread
            t = await db["classified_threads"].find_one({"thread_id": tid}, {"status": 1, "trace_schema_id": 1})
            print(f"    {tid} (status={t.get('status')}, schema={t.get('trace_schema_id')})")

    # Check reports
    print("\n--- Reports ---")
    report = await db["reports"].find_one(sort=[("generated_at", -1)])
    if report:
        print(f"  Latest report generated_at: {report.get('generated_at')}")
        print(f"  Has engineering_report: {bool(report.get('engineering_report'))}")
        print(f"  Has product_report: {bool(report.get('product_report'))}")
    else:
        print("  No reports found")

    await disconnect_db()


if __name__ == "__main__":
    asyncio.run(main())
