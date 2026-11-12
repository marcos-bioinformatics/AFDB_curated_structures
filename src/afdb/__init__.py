"""Unified AFDB pipeline package."""

# The package version, read by the build (pyproject.toml: dynamic version).
__version__ = "0.2.0"
# User-Agent of the AlphaFold DB requests, written into the download configs of afdb batch prepare
# (and the config/production templates) and sent by afdb batch pae.
USER_AGENT = (
    f"afdb-curated-structures/{__version__} "
    "(+https://github.com/marcos-bioinformatics/afdb-curated-structures)"
)
