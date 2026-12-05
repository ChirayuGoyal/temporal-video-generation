"""Temporal worker entrypoint."""

from __future__ import annotations

import asyncio
import logging

from temporalio.client import Client
from temporalio.worker import Worker

from uvg_core.settings import get_settings
from uvg_worker.activities import (
    assemble_activity,
    closed_loop_activity,
    generate_segment_activity,
    mark_job_status_activity,
    plan_activity,
)
from uvg_worker.db import init_db
from uvg_worker.workflows import GenerateVideoWorkflow


async def run_worker() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    try:
        await init_db()
    except Exception as exc:  # noqa: BLE001
        logging.warning("DB init failed (will continue with file mirror): %s", exc)

    client = await Client.connect(settings.temporal_host, namespace=settings.temporal_namespace)
    worker = Worker(
        client,
        task_queue=settings.task_queue,
        workflows=[GenerateVideoWorkflow],
        activities=[
            plan_activity,
            generate_segment_activity,
            closed_loop_activity,
            assemble_activity,
            mark_job_status_activity,
        ],
    )
    logging.info("UVG worker started on queue=%s", settings.task_queue)
    await worker.run()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
