"""Parse the JSON a chat model writes back, code fence included.

Some models (the cloud one of the live stack, at least) answer with a Markdown
code fence around their JSON — ```json ... ``` — even when the prompt asks for
bare JSON and even with `json_mode=False`. `json.loads` rejects that at the
first backtick, so every pipeline that parses a model answer goes through
`parse_model_json` instead.

The function raises `json.JSONDecodeError` on anything it cannot parse, so each
caller keeps its own error message and its own `ChatError`.
"""

import json
import re
from typing import Any

# A fence opens with ``` and an optional language tag, and closes with ```. The
# payload keeps its own leading and trailing whitespace, which `json.loads` allows.
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)\r?\n?```[ \t]*$", re.DOTALL)


def parse_model_json(content: str) -> Any:
    """Parse the JSON of a model answer, stripping a surrounding Markdown fence.

    :param content: the answer of the model, fenced or not
    :returns: whatever the payload holds (an object, a list, a scalar)
    :raises json.JSONDecodeError: when the payload is not JSON
    """
    text = content.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    return json.loads(text)
