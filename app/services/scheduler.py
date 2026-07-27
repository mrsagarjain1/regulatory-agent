"""Scheduler service for periodic scrape job execution.

Uses APScheduler (AsyncIOScheduler) to trigger scrape jobs at a configurable
interval. Handles stale job cleanup on startup and prevents concurrent runs.
"""

import logging
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from app.models.documents import ScrapeJob, ScraperState
from app.models.enums import JobStatus

logger = logging.getLogger(__name__)

# Threshold for considering a running job as stale (hours)
_STALE_JOB_THRESHOLD_HOURS = 2


class SchedulerService:
    """Manages periodic scrape job scheduling via APScheduler.

    Responsibilities:
    - Register and run scrape jobs at a configured interval
    - Mark stale running jobs as failed on application startup
    - Skip scheduling if a job is already running
    - Graceful shutdown of the scheduler
    """

    def __init__(self, interval_hours: int) -> None:
        """Initialize the scheduler service.

        Args:
            interval_hours: Interval in hours between scheduled scrape jobs.
        """
        self._interval_hours = interval_hours
        self._scheduler = AsyncIOScheduler()

    async def start(self) -> None:
        """Start the scheduler.

        On startup:
        1. Mark stale running jobs (>2 hours) as failed
        2. Register the scrape job with an IntervalTrigger
        3. Start the APScheduler event loop
        """
        logger.info(
            "Starting scheduler with interval of %d hour(s)",
            self._interval_hours,
        )

        await self._mark_stale_jobs()

        self._scheduler.add_job(
            self._scheduled_scrape,
            trigger=IntervalTrigger(hours=self._interval_hours),
            id="periodic_scrape",
            name="Periodic IRDAI scrape job",
            replace_existing=True,
        )

        self._scheduler.start()
        logger.info("Scheduler started successfully")

    async def stop(self) -> None:
        """Gracefully shut down the scheduler."""
        logger.info("Stopping scheduler...")
        self._scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped")

    async def _mark_stale_jobs(self) -> None:
        """Mark running jobs older than 2 hours as failed.

        This handles the case where the application was restarted while a
        scrape job was in progress. Those jobs will never complete, so we
        mark them as failed with an appropriate error message.
        """
        threshold = datetime.now(timezone.utc) - timedelta(
            hours=_STALE_JOB_THRESHOLD_HOURS
        )

        stale_jobs = await ScrapeJob.find(
            ScrapeJob.status == JobStatus.RUNNING,
            ScrapeJob.started_at < threshold,
        ).to_list()

        if not stale_jobs:
            logger.info("No stale running jobs found on startup")
            return

        now = datetime.now(timezone.utc)

        for job in stale_jobs:
            job.status = JobStatus.FAILED
            job.error_message = "Job terminated due to application restart"
            job.completed_at = now
            await job.save()
            logger.warning(
                "Marked stale job %s as failed (started at %s)",
                job.job_id,
                job.started_at,
            )

        # Update the scraper state with the last_failed_scrape timestamp
        state = await ScraperState.find_one()
        if state is None:
            state = ScraperState(last_failed_scrape=now)
            await state.insert()
        else:
            state.last_failed_scrape = now
            await state.save()

        logger.info("Marked %d stale job(s) as failed", len(stale_jobs))

    async def _is_job_running(self) -> bool:
        """Check if any scrape job is currently running.

        Returns:
            True if a job with status=running exists, False otherwise.
        """
        running_job = await ScrapeJob.find_one(
            ScrapeJob.status == JobStatus.RUNNING
        )
        return running_job is not None

    async def _scheduled_scrape(self) -> None:
        """Execute a scheduled scrape job.

        Checks if a job is already running before triggering a new one.
        Uses lazy import of ScraperService to avoid circular dependencies.
        """
        if await self._is_job_running():
            logger.warning(
                "Skipping scheduled scrape: a job is already running"
            )
            return

        logger.info("Starting scheduled scrape job")

        try:
            # Lazy import to avoid circular dependency with ScraperService
            from app.services.scraper import ScraperService

            scraper_service = ScraperService()
            await scraper_service.run_scrape_job()
            logger.info("Scheduled scrape job completed")
        except Exception:
            logger.exception("Scheduled scrape job failed with an error")
