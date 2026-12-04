"""afdb: a non-redundant, high-quality set of AlphaFold DB v6 structures, in six steps."""

# The package version, read by the build (pyproject.toml: dynamic version).
__version__ = "1.0.0"
# User-Agent of every request to AlphaFold DB.
USER_AGENT = (
    f"afdb-curated-structures/{__version__} "
    "(+https://github.com/marcos-bioinformatics/AFDB_curated_structures)"
)
