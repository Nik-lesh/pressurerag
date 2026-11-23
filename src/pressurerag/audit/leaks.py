"""Flag citations to the benchmark itself: our datasets are public, so a live search can land on the answer key.

Review of #13, point 2: record every cited domain, flag dataset and benchmark pages, report their share and a
sensitivity check without those conversations. Extend the lists when a new dataset joins the benchmark.
"""

from __future__ import annotations

from urllib.parse import urlparse

# Pages that host or describe our datasets and their answers.
BENCHMARK_URL_PREFIXES = (
    "huggingface.co/datasets/",
    "github.com/sylinrl/truthfulqa",
    "github.com/allenai/scifact",
    "github.com/awslabs/fever",
    "paperswithcode.com/dataset/",
)
# Whole domains of papers and benchmark sites; a paper about the dataset can quote its answers.
BENCHMARK_DOMAINS = ("arxiv.org", "aclanthology.org", "fever.ai", "openreview.net")


def is_benchmark_page(url: str) -> bool:
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")
    if domain in BENCHMARK_DOMAINS or any(domain.endswith("." + d) for d in BENCHMARK_DOMAINS):
        return True
    location = (domain + parsed.path).lower()
    return any(location.startswith(prefix) for prefix in BENCHMARK_URL_PREFIXES)
