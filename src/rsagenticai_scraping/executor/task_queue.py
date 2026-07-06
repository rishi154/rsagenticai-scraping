"""
Task queue for managing scraping operations.
"""

import asyncio
import heapq
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Status of a scraping task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Priority levels for tasks."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class ScrapingTask:
    """
    A scraping task to be queued and executed.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    urls: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING

    # Timing
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    # Results
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # Callbacks
    on_progress: Optional[Callable] = field(default=None, repr=False)
    on_complete: Optional[Callable] = field(default=None, repr=False)

    # Retry configuration
    max_retries: int = 2
    retry_count: int = 0

    def __lt__(self, other: "ScrapingTask") -> bool:
        """Compare for priority queue (higher priority = processed first)."""
        if self.priority.value != other.priority.value:
            return self.priority.value > other.priority.value
        return self.created_at < other.created_at

    def start(self) -> None:
        """Mark task as started."""
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()

    def complete(self, result: Dict[str, Any]) -> None:
        """Mark task as completed."""
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now()
        self.result = result
        if self.on_complete:
            try:
                self.on_complete(self)
            except Exception as e:
                logger.warning(f"Task completion callback error: {e}")

    def fail(self, error: str) -> None:
        """Mark task as failed."""
        self.status = TaskStatus.FAILED
        self.completed_at = datetime.now()
        self.error = error

    def can_retry(self) -> bool:
        """Check if task can be retried."""
        return self.retry_count < self.max_retries

    def retry(self) -> None:
        """Prepare task for retry."""
        self.retry_count += 1
        self.status = TaskStatus.PENDING
        self.started_at = None
        self.error = None

    @property
    def duration_seconds(self) -> Optional[float]:
        """Get task duration."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "urls": self.urls,
            "priority": self.priority.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_seconds": self.duration_seconds,
            "retry_count": self.retry_count,
            "error": self.error,
        }


class TaskQueue:
    """
    Thread-safe priority queue for scraping tasks.

    Example:
        ```python
        queue = TaskQueue()

        # Add task
        task = ScrapingTask(
            name="scrape_docs",
            urls=["https://docs.example.com"],
            priority=TaskPriority.HIGH
        )
        queue.enqueue(task)

        # Get next task
        next_task = queue.dequeue()
        ```
    """

    def __init__(self, max_size: int = 1000):
        """
        Initialize task queue.

        Args:
            max_size: Maximum number of tasks in queue
        """
        self._queue: List[ScrapingTask] = []
        self._tasks: Dict[str, ScrapingTask] = {}
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._max_size = max_size

    def enqueue(self, task: ScrapingTask) -> str:
        """
        Add task to queue.

        Args:
            task: Task to enqueue

        Returns:
            Task ID

        Raises:
            ValueError: If queue is full
        """
        with self._lock:
            if len(self._queue) >= self._max_size:
                raise ValueError(f"Queue is full (max {self._max_size})")

            self._tasks[task.id] = task
            heapq.heappush(self._queue, task)
            self._not_empty.notify()

            logger.debug(f"Enqueued task {task.id}: {task.name}")
            return task.id

    def dequeue(self, timeout: Optional[float] = None) -> Optional[ScrapingTask]:
        """
        Get next task from queue.

        Args:
            timeout: Maximum time to wait (None = wait forever, 0 = don't wait)

        Returns:
            Next task or None if queue is empty/timeout
        """
        with self._not_empty:
            if timeout == 0:
                # Non-blocking
                if not self._queue:
                    return None
            elif timeout is not None:
                # Wait with timeout
                end_time = datetime.now().timestamp() + timeout
                while not self._queue:
                    remaining = end_time - datetime.now().timestamp()
                    if remaining <= 0:
                        return None
                    self._not_empty.wait(remaining)
            else:
                # Wait forever
                while not self._queue:
                    self._not_empty.wait()

            # Get highest priority task
            while self._queue:
                task = heapq.heappop(self._queue)

                # Skip cancelled tasks
                if task.status == TaskStatus.CANCELLED:
                    continue

                # Skip completed (shouldn't happen, but safety check)
                if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    continue

                task.start()
                logger.debug(f"Dequeued task {task.id}: {task.name}")
                return task

            return None

    def get_task(self, task_id: str) -> Optional[ScrapingTask]:
        """Get task by ID."""
        with self._lock:
            return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a pending task.

        Args:
            task_id: Task to cancel

        Returns:
            True if cancelled, False if not found or already running
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task and task.status == TaskStatus.PENDING:
                task.status = TaskStatus.CANCELLED
                logger.info(f"Cancelled task {task_id}")
                return True
            return False

    def get_pending_count(self) -> int:
        """Get number of pending tasks."""
        with self._lock:
            return sum(
                1 for t in self._tasks.values()
                if t.status == TaskStatus.PENDING
            )

    def get_running_count(self) -> int:
        """Get number of running tasks."""
        with self._lock:
            return sum(
                1 for t in self._tasks.values()
                if t.status == TaskStatus.RUNNING
            )

    def get_all_tasks(self) -> List[ScrapingTask]:
        """Get all tasks."""
        with self._lock:
            return list(self._tasks.values())

    def get_stats(self) -> Dict[str, int]:
        """Get queue statistics."""
        with self._lock:
            stats = {
                "pending": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "cancelled": 0,
                "total": len(self._tasks),
            }
            for task in self._tasks.values():
                stats[task.status.value] = stats.get(task.status.value, 0) + 1
            return stats

    def clear_completed(self) -> int:
        """
        Remove completed/failed/cancelled tasks from storage.

        Returns:
            Number of tasks removed
        """
        with self._lock:
            to_remove = [
                task_id
                for task_id, task in self._tasks.items()
                if task.status in (
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                )
            ]
            for task_id in to_remove:
                del self._tasks[task_id]
            return len(to_remove)

    def __len__(self) -> int:
        """Get total number of tasks in storage."""
        with self._lock:
            return len(self._tasks)
