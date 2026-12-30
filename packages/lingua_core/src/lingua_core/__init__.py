"""Native-script processing primitives without language inference."""

from .text import TextRecord, graphemes, script_counts, text_statistics, vocabulary

__all__ = ["TextRecord", "graphemes", "script_counts", "text_statistics", "vocabulary"]
