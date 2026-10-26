import os

import uvicorn

from src.config import settings

if __name__ == "__main__":
    uvicorn.run(
        app="src.app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "0") == "1",  # dev only
        workers=1,
        ws_max_size=settings.max_frame_bytes * 4 // 3 + 4096,
        ws_max_queue=1,  # Avoid buffering stale camera frames per connection
    )
