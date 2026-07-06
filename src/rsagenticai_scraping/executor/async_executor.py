"""
Async executor for running scraping tasks in the background.
"""

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from .task_queue import TaskQueue, ScrapingTask, TaskStatus
from ..agent.scraping_agent import ScrapingAgent

logger = logging.getLogger(__name__)


class AsyncScrapingExecutor:
    """
    Background executor for scraping tasks.

    Runs scraping operations asynchronously, allowing applications
    to queue tasks and receive results via callbacks.

    Example:
        ```python
        from rsagenticai_scraping import AsyncScrapingExecutor, ScrapingTask

        executor = AsyncScrapingExecutor(llm=your_llm)
        executor.start()

        # Queue a task
        task = ScrapingTask(
            name="scrape_docs",
            urls=["https://docs.example.com"]
        )
        task_id = executor.submit(task)

        # Check status
        status = executor.get_task_status(task_id)

        # Stop when done
        executor.stop()
        ```
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        max_workers: int = 3,
        queue: Optional[TaskQueue] = None,
    ):
        """
        Initialize the executor.

        Args:
            llm: LLM instance for agent
            max_workers: Maximum concurrent scraping operations
            queue: Task queue (creates default if None)
        """
        self.llm = llm
        self.max_workers = max_workers
        self.queue = queue or TaskQueue()

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._agents: Dict[str, ScrapingAgent] = {}

        # Callbacks
        self.on_task_complete: Optional[Callable[[ScrapingTask], None]] = None
        self.on_task_error: Optional[Callable[[ScrapingTask, Exception], None]] = None

    def start(self) -> None:
        """Start the executor."""
        if self._running:
            logger.warning("Executor already running")
            return

        self._running = True
        self._thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self._thread.start()
        logger.info(f"AsyncScrapingExecutor started with {self.max_workers} workers")

    def stop(self, wait: bool = True, timeout: float = 30.0) -> None:
        """
        Stop the executor.

        Args:
            wait: Whether to wait for running tasks
            timeout: Maximum time to wait
        """
        self._running = False

        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)

        if wait and self._thread:
            self._thread.join(timeout=timeout)

        logger.info("AsyncScrapingExecutor stopped")

    def submit(self, task: ScrapingTask) -> str:
        """
        Submit a task for execution.

        Args:
            task: Task to execute

        Returns:
            Task ID
        """
        return self.queue.enqueue(task)

    def submit_urls(
        self,
        urls: List[str],
        name: str = "",
        config: Optional[Dict[str, Any]] = None,
        on_complete: Optional[Callable] = None,
    ) -> str:
        """
        Convenience method to submit URLs for scraping.

        Args:
            urls: URLs to scrape
            name: Task name
            config: Scraping configuration
            on_complete: Completion callback

        Returns:
            Task ID
        """
        task = ScrapingTask(
            name=name or f"scrape_{len(urls)}_urls",
            urls=urls,
            config=config or {},
            on_complete=on_complete,
        )
        return self.submit(task)

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get task status.

        Args:
            task_id: Task ID

        Returns:
            Task status dict or None if not found
        """
        task = self.queue.get_task(task_id)
        return task.to_dict() if task else None

    def get_task_result(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get task result.

        Args:
            task_id: Task ID

        Returns:
            Task result or None
        """
        task = self.queue.get_task(task_id)
        if task and task.status == TaskStatus.COMPLETED:
            return task.result
        return None

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a pending task."""
        return self.queue.cancel_task(task_id)

    def get_stats(self) -> Dict[str, Any]:
        """Get executor statistics."""
        return {
            "running": self._running,
            "queue_stats": self.queue.get_stats(),
            "active_agents": len(self._agents),
        }

    def _run_event_loop(self) -> None:
        """Run the async event loop in a thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._worker_loop())
        except Exception as e:
            logger.error(f"Event loop error: {e}")
        finally:
            self._loop.close()

    async def _worker_loop(self) -> None:
        """Main worker loop that processes tasks."""
        semaphore = asyncio.Semaphore(self.max_workers)
        tasks: List[asyncio.Task] = []

        while self._running:
            # Get next task (non-blocking check)
            task = self.queue.dequeue(timeout=0.5)

            if task:
                # Create async task
                async def process_with_semaphore(t: ScrapingTask):
                    async with semaphore:
                        await self._process_task(t)

                async_task = asyncio.create_task(process_with_semaphore(task))
                tasks.append(async_task)

            # Clean up completed tasks
            tasks = [t for t in tasks if not t.done()]

            # Small delay to prevent busy loop
            await asyncio.sleep(0.1)

        # Wait for remaining tasks
        if tasks:
            logger.info(f"Waiting for {len(tasks)} tasks to complete...")
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _process_task(self, task: ScrapingTask) -> None:
        """Process a single scraping task."""
        logger.info(f"Processing task {task.id}: {task.name}")

        try:
            # Create agent for this task
            agent = ScrapingAgent(
                llm=self.llm,
                config=task.config,
            )
            self._agents[task.id] = agent

            # Set up progress callback
            if task.on_progress:
                agent.on_progress = task.on_progress

            # Create plan
            plan = await agent.create_plan(task.urls)

            # Auto-approve (executor tasks are pre-approved)
            plan.approve("executor")

            # Execute
            result = await agent.execute_plan(plan)

            # Complete task
            task.complete(result)

            # Global callback
            if self.on_task_complete:
                self.on_task_complete(task)

            logger.info(
                f"Task {task.id} completed: "
                f"{result.get('pages_successful', 0)} pages scraped"
            )

        except Exception as e:
            logger.error(f"Task {task.id} failed: {e}")

            # Handle retry
            if task.can_retry():
                task.retry()
                self.queue.enqueue(task)
                logger.info(f"Task {task.id} queued for retry ({task.retry_count}/{task.max_retries})")
            else:
                task.fail(str(e))
                if self.on_task_error:
                    self.on_task_error(task, e)

        finally:
            # Clean up agent
            self._agents.pop(task.id, None)

    def __enter__(self) -> "AsyncScrapingExecutor":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.stop()
