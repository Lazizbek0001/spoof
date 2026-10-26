"""Async coordination without leaving sibling inference awaiters running."""
import asyncio


async def gather_checks(*checks):
    tasks = [asyncio.create_task(check) for check in checks]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
