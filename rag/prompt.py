"""How passages are shown to the model, and how it cites them."""

import re
from collections.abc import Sequence

from rag.models import Chunk

CITATION = re.compile(r"\[([0-9a-f]{16})\]")


def format_sources(chunks: Sequence[Chunk]) -> str:
    """Each chunk fenced as untrusted data and labelled with its ID."""
    blocks = []
    for chunk in chunks:
        # Stop a source from closing its own fence and posing as prompt text.
        text = chunk.text.replace("</source", "</ source")
        blocks.append(
            f'<source id="{chunk.id}" file="{chunk.source}" heading="{chunk.heading}">\n'
            f"{text}\n</source>"
        )
    return "\n\n".join(blocks)
