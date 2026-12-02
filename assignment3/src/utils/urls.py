"""Canonical URL keys used by selection and leakage checks."""
from urllib.parse import urlsplit, urlunsplit


def canonical_url(url):
    parsed = urlsplit(str(url).strip())
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, "", ""))
