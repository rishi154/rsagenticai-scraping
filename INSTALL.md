# Installation Guide

## Local Development Installation

Since rsagenticai-scraping is not yet published to PyPI, install it locally:

### Option 1: Editable Install (Recommended for Development)

```bash
cd c:\work\my-github-repos\rsagenticai-scraping
pip install -e .
```

This installs the package in "editable" mode - changes to the code are immediately reflected.

### Option 2: Regular Install

```bash
cd c:\work\my-github-repos\rsagenticai-scraping
pip install .
```

### Option 3: With Optional Dependencies

```bash
# With vector database support
pip install -e ".[vector]"

# With all features
pip install -e ".[all]"
```

## Verify Installation

```python
# Test import
from rsagenticai_scraping import ProductionScraper
from rsagenticai_chunking import ChunkingManager

print("✅ Installation successful!")
```

## Run GlobalPay Demo

```bash
cd c:\work\my-github-repos\rsagenticai-scraping\demos\examples
python globalpay_scraping_demo.py
```

## Dependencies

The package will automatically install:
- requests
- beautifulsoup4
- aiohttp
- numpy

Optional dependencies (install with `[all]`):
- playwright
- selenium
- PyPDF2
- python-docx
- chromadb
- sentence-transformers
