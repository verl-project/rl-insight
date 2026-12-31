# Copyright (c) 2026 verl-project authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script provides functionality to validate all URLs found within the project's documentation files.
It recursively scans the '/docs' directory, extracts all HTTP/HTTPS links, and verifies their availability
by sending network requests. A pytest test case is included to ensure all documentation links are valid.

The main features include:
- Recursive file traversal of the documentation directory.
- URL extraction using regular expressions.
- HTTP HEAD request validation with timeout handling.
- Comprehensive pytest assertion for CI/CD integration.
"""

import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

# Configuration Constants
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]
DOCS_FOLDER = PROJECT_ROOT / "docs"
URL_PATTERN = re.compile(r"https?://[^\s\[\]()\"'>]+")
MARKDOWN_LINK_PATTERN = re.compile(r"\[[^\]]*\]\((https?://[^\s)]+)(?:\s+[^)]*)?\)")
TIMEOUT = 5  # request timeout
URL_CHECK_ATTEMPTS = 3
URL_CHECK_RETRY_DELAY = 1
TEMPLATE_MARKERS = ("<", "${", "{")
TEXT_SUFFIXES = {".md", ".rst", ".txt", ".py"}

# Hosts that GitHub-hosted CI runners cannot reach (overseas egress is blocked
# by their WAF/geo policies), so their links must not be treated as broken.
CI_UNREACHABLE_HOSTS = frozenset({"gitcode.com"})


def get_all_files_in_docs() -> list[Path]:
    """
    Recursively get all files in the docs directory.
    """
    files = []
    for root, _, filenames in os.walk(DOCS_FOLDER):
        for filename in filenames:
            file_path = Path(root) / filename
            if file_path.suffix in TEXT_SUFFIXES:
                files.append(file_path)
    return files


def extract_urls_from_file(file_path: Path) -> list[str]:
    """
    Extract all URLs from a given file using regex pattern.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        markdown_urls = MARKDOWN_LINK_PATTERN.findall(content)
        content_without_markdown_links = MARKDOWN_LINK_PATTERN.sub("", content)
        return markdown_urls + URL_PATTERN.findall(content_without_markdown_links)
    except Exception as e:
        print(f"Could not read file {file_path}: {str(e)}")
        return []


def test_extract_urls_from_markdown_link(tmp_path: Path) -> None:
    content = (
        "[https://example.com/guide](https://example.com/guide)\n"
        "https://example.com/plain"
    )
    file_path = tmp_path / "links.md"
    file_path.write_text(content, encoding="utf-8")

    assert extract_urls_from_file(file_path) == [
        "https://example.com/guide",
        "https://example.com/plain",
    ]


def is_url_valid(url: str) -> bool:
    """
    Check if a URL is reachable (status code 200 ~ 399).
    """
    for attempt in range(URL_CHECK_ATTEMPTS):
        try:
            response = requests.head(url, timeout=TIMEOUT, allow_redirects=True)
            if 200 <= response.status_code < 400:
                return True
            if response.status_code in {403, 405, 429}:
                with requests.get(
                    url,
                    timeout=TIMEOUT,
                    allow_redirects=True,
                    stream=True,
                ) as response:
                    if 200 <= response.status_code < 400:
                        return True
            if response.status_code < 500 and response.status_code != 429:
                return False
        except requests.exceptions.RequestException:
            pass

        if attempt + 1 < URL_CHECK_ATTEMPTS:
            time.sleep(URL_CHECK_RETRY_DELAY * (attempt + 1))

    return False


def is_template_url(url: str) -> bool:
    """
    Skip documentation placeholders, such as http://<server-ip> or shell
    template URLs containing ${VERSION}. They are examples, not reachable URLs.
    """
    return any(marker in url for marker in TEMPLATE_MARKERS)


def is_ci_unreachable_host(url: str) -> bool:
    """
    Skip links on hosts that GitHub-hosted runners cannot reach, such as
    gitcode.com behind Huawei Cloud WAF. The links stay in the docs because
    they work for users; only the CI reachability check ignores them.
    """
    host = (urlparse(url).hostname or "").lower()
    # Loopback examples refer to the reader's services, never a public site.
    if host in {"127.0.0.1", "localhost", "::1"}:
        return True
    return any(
        host == skipped or host.endswith("." + skipped)
        for skipped in CI_UNREACHABLE_HOSTS
    )


def test_is_ci_unreachable_host() -> None:
    assert is_ci_unreachable_host("http://127.0.0.1:18081/mcp")
    assert is_ci_unreachable_host("http://localhost:18081/mcp")
    assert is_ci_unreachable_host("http://[::1]:18081/mcp")
    assert not is_ci_unreachable_host("https://127.0.0.1.example.com/mcp")
    assert not is_ci_unreachable_host("https://localhost@example.com/mcp")
    assert not is_ci_unreachable_host("https://example.com/127.0.0.1")
    assert is_ci_unreachable_host("https://gitcode.com/Ascend/slime-ascend")
    assert is_ci_unreachable_host("https://www.gitcode.com/Ascend/slime-ascend")
    assert not is_ci_unreachable_host("https://github.com/verl-project/rl-insight")
    assert not is_ci_unreachable_host("https://notgitcode.com/example")


def test_docs_folder_all_urls_are_valid():
    """
    Test that all URLs inside docs directory files are valid and reachable.
    """
    all_files = get_all_files_in_docs()
    invalid_links = []
    skipped_links = []

    for file in all_files:
        urls = extract_urls_from_file(file)
        for url in urls:
            if is_template_url(url):
                continue
            if is_ci_unreachable_host(url):
                skipped_links.append(f"{file} -> {url}")
                continue
            if not is_url_valid(url):
                invalid_links.append(f"{file} -> {url}")

    if skipped_links:
        print(f"Skipped {len(skipped_links)} CI-unreachable URLs:")
        for link in skipped_links:
            print(f"  {link}")

    # Assert no invalid links exist
    assert len(invalid_links) == 0, (
        f"Found {len(invalid_links)} invalid URLs in docs:\n" + "\n".join(invalid_links)
    )
