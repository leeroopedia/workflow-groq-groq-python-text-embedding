"""Groq client initialization.

Handles authentication and client configuration for the Groq API.
The API key is read from the GROQ_API_KEY environment variable by default,
or can be passed explicitly.
"""

from __future__ import annotations

import logging
from typing import Optional

from groq import Groq

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: int = 2,
) -> Groq:
    """Create and return a configured Groq client.

    Args:
        api_key: Groq API key. If ``None``, the SDK reads ``GROQ_API_KEY``
            from the environment.
        base_url: Override the default API base URL (``https://api.groq.com``).
        timeout: Request timeout in seconds. ``None`` uses the SDK default.
        max_retries: Maximum number of automatic retries for failed requests.

    Returns:
        A ready-to-use :class:`groq.Groq` client instance.

    Raises:
        groq.AuthenticationError: If no valid API key is available.
    """
    kwargs: dict = {"max_retries": max_retries}
    if api_key is not None:
        kwargs["api_key"] = api_key
    if base_url is not None:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout

    client = Groq(**kwargs)
    logger.info("Groq client initialised (base_url=%s)", client.base_url)
    return client
