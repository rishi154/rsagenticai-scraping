#!/usr/bin/env python3
"""
Background Scraping Example

Demonstrates running scraping tasks in the background using the executor.
"""

import sys
import time
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rsagenticai_scraping import AsyncScrapingExecutor, ScrapingTask
from rsagenticai_scraping.executor.task_queue import TaskPriority


def main():
    """Background scraping with task queue."""
    print("=" * 60)
    print("AI-Powered Scraping Agent - Background Execution")
    print("=" * 60)

    # Create executor
    executor = AsyncScrapingExecutor(
        llm=None,  # Rule-based for this example
        max_workers=2,
    )

    # Set up callbacks
    def on_complete(task):
        print(f"\n   Task {task.id} completed!")
        if task.result:
            print(f"   - Pages: {task.result.get('pages_successful', 0)}")
            print(f"   - Duration: {task.result.get('duration_seconds', 0):.1f}s")

    def on_error(task, error):
        print(f"\n   Task {task.id} failed: {error}")

    executor.on_task_complete = on_complete
    executor.on_task_error = on_error

    # Start executor
    print("\n1. Starting executor...")
    executor.start()

    # Submit tasks
    print("\n2. Submitting tasks...")

    # High priority task
    task1 = ScrapingTask(
        name="globalpay_docs",
        urls=["https://developer.globalpayments.com/"],
        priority=TaskPriority.HIGH,
        config={"max_pages": 5, "max_depth": 1},
    )
    task1_id = executor.submit(task1)
    print(f"   Submitted task 1: {task1_id} (priority: HIGH)")

    # Normal priority task
    task2 = ScrapingTask(
        name="globalpay_api",
        urls=["https://developer.globalpayments.com/api"],
        priority=TaskPriority.NORMAL,
        config={"max_pages": 5, "max_depth": 1},
    )
    task2_id = executor.submit(task2)
    print(f"   Submitted task 2: {task2_id} (priority: NORMAL)")

    # Monitor progress
    print("\n3. Monitoring progress...")
    while True:
        stats = executor.get_stats()
        queue_stats = stats["queue_stats"]

        print(f"   Queue: pending={queue_stats['pending']}, "
              f"running={queue_stats['running']}, "
              f"completed={queue_stats['completed']}")

        # Check if all done
        if queue_stats["pending"] == 0 and queue_stats["running"] == 0:
            break

        time.sleep(2)

    # Get results
    print("\n4. Final Results:")

    result1 = executor.get_task_result(task1_id)
    if result1:
        print(f"   Task 1: {result1.get('pages_successful', 0)} pages scraped")

    result2 = executor.get_task_result(task2_id)
    if result2:
        print(f"   Task 2: {result2.get('pages_successful', 0)} pages scraped")

    # Cleanup
    print("\n5. Stopping executor...")
    executor.stop()

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
