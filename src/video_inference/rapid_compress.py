"""Backward-compatible entry point and re-exports for ``video-compress-rapid``."""

from __future__ import annotations

from .compress import (  # noqa: F401
    VIDEO_EXTENSIONS,
    CompressionResult,
    RapidCompressionConfig,
    build_arg_parser,
    compress_video,
    discover_videos,
    main,
    run_rapid_compression,
)

if __name__ == "__main__":
    main()
