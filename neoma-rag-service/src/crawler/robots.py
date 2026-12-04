"""crawler/robots.py - robots.txt parser and crawl-delay compliance guard."""

from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx


class RobotsGuard:
    """Caches robots.txt per host and enforces allow/disallow and Crawl-delay rules.

    Purpose: centralize politeness checks so the fetcher never hits disallowed paths
    or requests faster than the stricter of sources.yaml and robots.txt.
    """

    def __init__(
        self,
        user_agent: str,
        default_delay: float = 20.0,
        respect_robots: bool = True,
    ) -> None:
        self.user_agent = user_agent
        self.default_delay = default_delay
        self.respect_robots = respect_robots
        self._parsers: dict[str, RobotFileParser] = {}

    def load_from_text(self, host: str, robots_text: str) -> None:
        """Parse and cache a robots.txt document from raw text (useful offline/in tests)."""
        parser = RobotFileParser()
        parser.parse(robots_text.splitlines())
        self._parsers[host] = parser

    async def ensure_loaded(self, host: str, client: httpx.AsyncClient) -> None:
        """Fetch https://<host>/robots.txt once and cache its rules for that host."""
        if not self.respect_robots or host in self._parsers:
            return

        response = await client.get(f"https://{host}/robots.txt")
        if response.status_code == 200:
            self.load_from_text(host, response.text)
        else:
            # If no robots.txt exists (e.g. 404), default to allowing fetches with default_delay
            self.load_from_text(host, "")

    def can_fetch(self, url: str) -> bool:
        """Return True if our user_agent is allowed to fetch the given URL."""
        if not self.respect_robots:
            return True

        host = urlparse(url).netloc
        parser = self._parsers.get(host)
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)

    def effective_delay(self, host: str) -> float:
        """Return the stricter delay between our configured minimum and robots.txt Crawl-delay."""
        if not self.respect_robots:
            return self.default_delay

        parser = self._parsers.get(host)
        if parser is None:
            return self.default_delay

        robots_delay = parser.crawl_delay(self.user_agent)
        if robots_delay is None:
            return self.default_delay
        return max(self.default_delay, float(robots_delay))
