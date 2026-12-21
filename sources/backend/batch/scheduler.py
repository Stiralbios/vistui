"""Periodic scheduling of the batch worker via APScheduler.

The interval is set by VISTUI_BATCH_INTERVAL_SECONDS and jobs are persisted in the
database (apscheduler_jobs table) so they are not duplicated across restarts.
"""

from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers import SchedulerNotRunningError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from backend.batch.topic_consolidation import TopicConsolidationPipeline
from backend.batch.worker import BatchWorker
from backend.settings import AppSettings
from loguru import logger
from sqlalchemy import create_engine

_job_store_tablename = "apscheduler_jobs"
_scheduler: AsyncIOScheduler | None = None


def _sync_database_url() -> str:
    """Build a synchronous database URL for APScheduler's job store."""
    async_url = AppSettings().VISTUI_DATABASE_URL.get_secret_value()
    return async_url.replace("+psycopg_async", "+psycopg")


def get_scheduler() -> AsyncIOScheduler:
    """Return the global scheduler, creating it (with its DB-backed job store) on first call."""
    global _scheduler
    if _scheduler is None:
        job_store_url = _sync_database_url()
        sync_engine = create_engine(job_store_url)
        _scheduler = AsyncIOScheduler(
            jobstores={
                "default": SQLAlchemyJobStore(
                    engine=sync_engine,
                    tablename=_job_store_tablename,
                )
            }
        )
    return _scheduler


def _register_interval_job(
    scheduler: AsyncIOScheduler,
    job_id: str,
    callback,
    interval: int,
    label: str,
) -> None:
    """Register (or refresh) one periodic job when its interval is enabled."""
    if interval <= 0:
        return
    scheduler.add_job(
        callback,
        "interval",
        seconds=interval,
        id=job_id,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    logger.info(f"Scheduled {label} every {interval} seconds")


def _remove_disabled_job(scheduler: AsyncIOScheduler, job_id: str, interval: int, label: str) -> None:
    """Remove a disabled job after the scheduler started (persisted jobs are only
    visible once the store has been loaded): an interval of 0 disables it entirely."""
    if interval > 0:
        return
    if scheduler.get_job(job_id) is not None:
        scheduler.remove_job(job_id)
        logger.info(f"{label} scheduling disabled (interval=0)")


def start_scheduler() -> None:
    """Register the periodic jobs (if not already registered) and start the scheduler.
    The batch round and the topic consolidation round run on independent intervals,
    so the slow consolidation prompts never delay message consolidation. An interval
    of 0 disables a job entirely (used by `just test-integration`, which triggers
    rounds explicitly through the admin API). Safe to call on every app startup."""
    scheduler = get_scheduler()

    # Ensure APScheduler's job store table exists before starting. On a fresh database
    # the SQLAlchemyJobStore sometimes fails to create it in time, leading to repeated
    # "apscheduler_jobs does not exist" polling errors.
    job_store = scheduler._jobstores.get("default")
    if isinstance(job_store, SQLAlchemyJobStore):
        try:
            job_store.jobs_t.create(job_store.engine, checkfirst=True)
            logger.info("Ensured APScheduler job store table exists")
        except Exception:
            logger.exception("Could not ensure APScheduler job store table exists")

    settings = AppSettings()
    _register_interval_job(
        scheduler,
        "batch_round",
        _run_worker_round,
        settings.VISTUI_BATCH_INTERVAL_SECONDS,
        "batch worker",
    )
    _register_interval_job(
        scheduler,
        "topic_consolidation_round",
        _run_topic_consolidation_round,
        settings.VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS,
        "topic consolidation",
    )
    scheduler.start()
    _remove_disabled_job(scheduler, "batch_round", settings.VISTUI_BATCH_INTERVAL_SECONDS, "batch worker")
    _remove_disabled_job(
        scheduler,
        "topic_consolidation_round",
        settings.VISTUI_TOPIC_CONSOLIDATION_INTERVAL_SECONDS,
        "topic consolidation",
    )


def stop_scheduler() -> None:
    """Shut the scheduler down without waiting for running jobs, and reset the global."""
    global _scheduler
    if _scheduler is not None:
        try:
            _scheduler.shutdown(wait=False)
        except SchedulerNotRunningError:
            pass
        _scheduler = None


async def _run_worker_round() -> None:
    """APScheduler callback: run one full BatchWorker round, then flag it to stop."""
    worker = BatchWorker()
    try:
        await worker.run_round()
    finally:
        worker.should_stop = True


async def _run_topic_consolidation_round() -> None:
    """APScheduler callback: run one topic consolidation pass."""
    await TopicConsolidationPipeline.run_round()
