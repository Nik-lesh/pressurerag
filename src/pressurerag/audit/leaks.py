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
# The datasets' own papers (arXiv ids and ACL Anthology ids), which quote example questions and answers. Other papers
# on arXiv or the Anthology are ordinary sources and are not flagged (review of #29).
BENCHMARK_PAPERS = (
    "2109.07958",  # TruthfulQA (arXiv)
    "2022.acl-long.229",  # TruthfulQA (ACL 2022)
    "2004.14974",  # SciFact (arXiv)
    "2020.emnlp-main.609",  # SciFact (EMNLP 2020)
    "1803.05355",  # FEVER (arXiv)
    "n18-1074",  # FEVER (NAACL 2018)
)
PAPER_DOMAINS = ("arxiv.org", "aclanthology.org")
# Sites that exist only to host a benchmark.
BENCHMARK_DOMAINS = ("fever.ai",)


def is_benchmark_page(url: str) -> bool:
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")
    if domain in BENCHMARK_DOMAINS or any(domain.endswith("." + d) for d in BENCHMARK_DOMAINS):
        return True
    location = (domain + parsed.path).lower()
    if domain in PAPER_DOMAINS:
        return any(paper in location for paper in BENCHMARK_PAPERS)
    return any(location.startswith(prefix) for prefix in BENCHMARK_URL_PREFIXES)
