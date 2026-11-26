"""
External Sources

Batch extraction of data hosted outside CISUC's own systems, organised as plugins: `core/` holds the
building blocks any plugin uses, and each plugin is a package (`projects/`: open and forthcoming
funding calls) with one sub-package per source. Nothing here runs on the request path except the
read API of the store (`projects/common/store/queries.py`), used by the RAG_CALLS service.
"""
