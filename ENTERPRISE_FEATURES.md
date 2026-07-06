# Enterprise Scraping Framework

## Professional Web Scraping Solution

This framework replicates and enhances functionality found in professional scraping tools like:
- **Octoparse** - Visual web scraping
- **ParseHub** - Point-and-click scraping  
- **Scrapy** - Python scraping framework
- **Screaming Frog** - SEO crawler
- **WebHarvy** - Visual scraper
- **Import.io** - Data extraction platform

## 🚀 Enterprise Features

### 1. **Comprehensive URL Discovery**
```python
from rsagenticai_scraping import EnterpriseScraper

scraper = EnterpriseScraper()
urls = scraper.discover_all_urls("https://developer.globalpay.com")
# Discovers URLs from:
# - sitemap.xml
# - robots.txt  
# - Deep crawling
# - Link following
```

### 2. **PDF Document Extraction**
```python
from rsagenticai_scraping import PDFScraper

pdf_scraper = PDFScraper()
pdfs = pdf_scraper.scrape_all_pdfs("https://developer.globalpay.com")
# Extracts text from all PDF documents
```

### 3. **Intelligent Deduplication**
```python
from rsagenticai_scraping import IntelligentScraper

scraper = IntelligentScraper()
plan = scraper.plan_scraping(urls)
results = scraper.execute_plan(urls, plan)
# Removes duplicate headers/footers while preserving unique content
```

### 4. **Specialized Domain Scrapers**
```python
from rsagenticai_scraping import GlobalPayScraper

scraper = GlobalPayScraper()
results = scraper.scrape_complete_documentation()
# Domain-specific optimizations for developer.globalpay.com
```

## 🎯 GlobalPay Specific Implementation

### Complete Documentation Scraper
```bash
cd demos/examples
python globalpay_complete_scraper.py
```

**Features:**
- ✅ **Sitemap Discovery** - Finds all documentation pages
- ✅ **API Endpoint Detection** - Extracts REST API endpoints
- ✅ **Code Example Extraction** - Captures code samples
- ✅ **PDF Documentation** - Processes PDF guides
- ✅ **Smart Deduplication** - Removes repeated navigation/headers
- ✅ **Adaptive Chunking** - Optimizes content for AI processing
- ✅ **Multiple Export Formats** - JSON, CSV output

### What Gets Scraped:
1. **Web Pages:**
   - `/api/*` - API documentation
   - `/guides/*` - Developer guides  
   - `/authentication/*` - Auth documentation
   - `/payments/*` - Payment processing
   - `/webhooks/*` - Webhook documentation

2. **PDF Documents:**
   - Integration guides
   - API reference PDFs
   - Developer manuals

3. **Extracted Content:**
   - API endpoints (GET, POST, PUT, DELETE)
   - Code examples (multiple languages)
   - Error codes and descriptions
   - Authentication methods

## 🔧 Advanced Configuration

### Enterprise Scraper Config
```python
config = {
    'robustness': {
        'requests_per_second': 2.0,
        'max_retries': 3,
        'timeout': 30
    },
    'filters': {
        'include_patterns': ['/api/', '/docs/'],
        'exclude_patterns': ['/blog/', '/news/'],
        'max_urls': 1000
    }
}
```

### GlobalPay Specific Filters
```python
globalpay_config = {
    'priority_paths': ['/api/', '/guides/', '/authentication/'],
    'exclude_paths': ['/blog/', '/legal/'],
    'api_endpoints': ['/api/payments', '/api/transactions']
}
```

## 📊 Output Examples

### Scraped Content Structure
```json
{
  "metadata": {
    "target": "https://developer.globalpay.com",
    "total_urls_discovered": 150,
    "web_pages": 45,
    "pdf_documents": 8,
    "total_chunks": 234
  },
  "api_content": {
    "endpoints": [
      {"method": "POST", "path": "/api/v1/payments"},
      {"method": "GET", "path": "/api/v1/transactions"}
    ],
    "code_examples": [
      {"language": "javascript", "code": "const payment = {...}"},
      {"language": "python", "code": "payment = {...}"}
    ]
  }
}
```

## 🚀 Usage Examples

### 1. Quick Scraping
```python
from rsagenticai_scraping import GlobalPayScraper

scraper = GlobalPayScraper()
results = scraper.scrape_complete_documentation()
scraper.save_results(results, './output')
```

### 2. Custom Enterprise Scraping
```python
from rsagenticai_scraping import EnterpriseScraper

scraper = EnterpriseScraper()
results = scraper.scrape_entire_site(
    "https://developer.globalpay.com",
    filters={
        'include_patterns': ['/api/', '/docs/'],
        'max_urls': 100
    }
)
```

### 3. PDF-Only Extraction
```python
from rsagenticai_scraping import PDFScraper

pdf_scraper = PDFScraper()
pdfs = pdf_scraper.scrape_all_pdfs("https://developer.globalpay.com")
```

## 🎯 Professional Tool Comparison

| Feature | Our Framework | Octoparse | ParseHub | Scrapy |
|---------|---------------|-----------|----------|--------|
| Visual Interface | ❌ | ✅ | ✅ | ❌ |
| Code-based | ✅ | ❌ | ❌ | ✅ |
| AI Deduplication | ✅ | ❌ | ❌ | ❌ |
| PDF Extraction | ✅ | ❌ | ❌ | Plugin |
| API Detection | ✅ | ❌ | ❌ | Custom |
| Adaptive Chunking | ✅ | ❌ | ❌ | ❌ |
| Domain Optimization | ✅ | Manual | Manual | Custom |

## 🔥 Key Advantages

1. **AI-Powered Deduplication** - Removes redundant content intelligently
2. **Domain-Specific Optimization** - Pre-configured for common sites
3. **Comprehensive Discovery** - Finds content other tools miss
4. **Developer-Friendly** - Code-based with full customization
5. **Enterprise-Ready** - Rate limiting, retries, monitoring
6. **Multi-Format Support** - Web, PDF, API content
7. **Adaptive Processing** - Optimizes for different content types

## 🎉 Ready for Production

The framework is production-ready with:
- ✅ Rate limiting and retry logic
- ✅ Error handling and logging  
- ✅ Content validation
- ✅ Multiple export formats
- ✅ Comprehensive documentation
- ✅ Domain-specific optimizations

Perfect for scraping developer.globalpay.com and similar documentation sites!