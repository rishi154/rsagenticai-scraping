# RSAgenticAI Scraping

**AI-Powered Web Scraping for RAG Applications**

A production-grade scraping system that uses LLM reasoning to intelligently plan, execute, and adapt web scraping operations.

## What's New in v0.3.0

- **AI-Powered ScrapingAgent**: Uses LLM for intelligent planning and decision making
- **Adaptive Execution**: Automatically adjusts to rate limiting and site behavior
- **Content Quality Evaluation**: AI evaluates content quality before indexing
- **Background Task Queue**: Run scraping operations asynchronously
- **Content Store**: Persistent storage with deduplication

**Includes two packages:**
- `rsagenticai_scraping` - AI-powered web scraping with content extraction
- `rsagenticai_chunking` - Advanced text chunking with 9 strategies

## Features

### AI-Powered Agent (New)
- **LLM-Powered Planning**: AI analyzes sites and creates optimal scraping strategies
- **Adaptive Behavior**: Dynamically adjusts delays, handles errors intelligently
- **Quality Evaluation**: AI scores content quality and decides what to keep
- **Background Execution**: Async task queue for non-blocking operations

### Core Features
- **Intelligent Content Detection**: Automatically detects content types (API docs, tutorials, articles)
- **Adaptive Scraping**: Handles static HTML, JavaScript SPAs, PDFs, Word documents
- **Smart Chunking**: 9 chunking strategies with automatic recommendation
- **Production Ready**: Rate limiting, retries, caching, monitoring
- **Relationship Tracking**: Links scattered content across pages
- **User Approval Workflow**: Review and approve scraping strategies before execution

## Installation

```bash
# Basic installation (scraping + chunking)
pip install rsagenticai-scraping

# With LLM support (for AI-powered decisions)
pip install rsagenticai-scraping[llm]

# With JavaScript rendering (Playwright)
pip install rsagenticai-scraping[js]

# Complete installation (all features)
pip install rsagenticai-scraping[all]
```

**This package is completely standalone** - includes scraping and chunking!

## Quick Start

### AI-Powered Scraping (Recommended)

```python
import asyncio
from rsagenticai_scraping import ScrapingAgent

async def main():
    # Create agent (with or without LLM)
    agent = ScrapingAgent(llm=your_llm)  # or ScrapingAgent() for rule-based

    # Create intelligent scraping plan
    plan = await agent.create_plan([
        "https://docs.example.com"
    ])

    print(f"Strategy: {plan.scraping_strategy.value}")
    print(f"Confidence: {plan.confidence:.0%}")
    print(f"Reasoning: {plan.reasoning}")

    # Execute plan
    if plan.approved:
        results = await agent.execute_plan()
        print(f"Scraped {results['pages_successful']} pages")
        print(f"High quality: {results['high_quality']}")

asyncio.run(main())
```

### Background Scraping with Task Queue

```python
from rsagenticai_scraping import AsyncScrapingExecutor, ScrapingTask

# Create executor
executor = AsyncScrapingExecutor(llm=your_llm, max_workers=3)
executor.start()

# Submit tasks
task = ScrapingTask(
    name="scrape_docs",
    urls=["https://docs.example.com"],
    config={"max_pages": 50}
)
task_id = executor.submit(task)

# Check status
status = executor.get_task_status(task_id)

# Cleanup
executor.stop()
```

### Legacy: Basic Scraping

```python
from rsagenticai_scraping import ProductionScraper

scraper = ProductionScraper(site_type='api_documentation')
results = await scraper.scrape_urls(['https://docs.example.com'])

for page in results['scraped_content']:
    print(f"URL: {page['url']}")
    print(f"Content: {page['content'][:200]}...")
```

### Scraping with Chunking

```python
from rsagenticai_scraping import ProductionScraper
from rsagenticai_chunking import ChunkingManager

# Scrape content
scraper = ProductionScraper(site_type='api_documentation')
results = await scraper.scrape_urls(['https://docs.example.com'])

# Chunk the content
chunker = ChunkingManager()
for page in results['scraped_content']:
    chunks = chunker.chunk_text(
        page['content'],
        {'method': 'semantic', 'chunk_size': 1000},
        page['url']
    )
    print(f"Created {len(chunks)} chunks from {page['url']}")
```

## Scraping Strategies

### Content Types
- **Static Web**: Fast HTML scraping with BeautifulSoup
- **Dynamic Web**: JavaScript rendering with Playwright/Selenium
- **PDF**: Text extraction from PDF documents
- **Word**: Content extraction from .docx files
- **API**: JSON/REST API content fetching

### Chunking Strategies
1. **Fixed Size**: Predictable chunk sizes
2. **Sentence**: Natural sentence boundaries
3. **Paragraph**: Logical paragraph grouping
4. **Markdown**: Header-based hierarchical chunking
5. **Code**: Function/class-aware code chunking
6. **Semantic**: Content similarity-based grouping
7. **Recursive**: Multi-strategy with fallbacks
8. **Adaptive**: Density-based size adjustment
9. **Agentic**: AI-powered intelligent chunking

## Domain Profiles

Pre-configured profiles for common site types:

```python
from rsagenticai_scraping import DomainProfiles

# Get profile for API documentation
profile = DomainProfiles.get_profile('api_documentation')

# Available profiles:
# - api_documentation
# - e_commerce
# - knowledge_base
# - news_media
```

## Advanced Features

### Intelligent Scraping with Approval

```python
from rsagenticai_scraping import IntelligentScraper

scraper = IntelligentScraper({
    'require_approval': True,
    'auto_approve_confidence': 0.85
})

# Creates plan and requests user approval
plan = scraper.plan_scraping(['https://docs.example.com'])

# Shows recommended chunking strategy with reasoning
# User can approve or select alternative
```

### Performance Optimization

```python
from rsagenticai_scraping import PerformanceOptimizer

optimizer = PerformanceOptimizer({
    'max_concurrent': 10,
    'cache_ttl': 3600,
    'batch_size': 50
})

# Async scraping with caching
results = await optimizer.scrape_urls_async(urls)
```

### Content Validation

```python
from rsagenticai_scraping import ContentValidator

validator = ContentValidator({
    'min_content_length': 100,
    'spam_patterns': ['click here', 'buy now']
})

validation = validator.validate_content(scraped_data)
if validation['is_valid']:
    print(f"Quality score: {validation['quality_score']}")
```

### Relationship Tracking

```python
from rsagenticai_scraping import RelationshipTracker

tracker = RelationshipTracker()
relationships = tracker.analyze_relationships(all_scraped_data)

# Find scattered topics across pages
for topic in relationships['scattered_topics']:
    print(f"{topic['topic']} appears on {topic['page_count']} pages")
```

## Configuration

```python
config = {
    'robustness': {
        'requests_per_second': 2.0,
        'max_retries': 3,
        'backoff_factor': 2.0
    },
    'validation': {
        'min_content_length': 150,
        'spam_patterns': ['cookie policy', 'privacy policy']
    },
    'performance': {
        'max_concurrent': 5,
        'batch_size': 20,
        'cache_ttl': 7200
    }
}

scraper = ProductionScraper(config)
```

## Use Cases

- **RAG Document Ingestion**: Scrape and chunk documentation for vector databases
- **API Documentation**: Extract API endpoints, examples, and descriptions
- **Knowledge Base Creation**: Build searchable knowledge bases from websites
- **Content Aggregation**: Collect and organize content from multiple sources
- **Research Data Collection**: Gather structured data from web sources

## Integration with RSAgenticAI

This package integrates seamlessly with the RSAgenticAI framework:

### Method 1: Using ScrapingIntegration

```python
from rsagenticai_scraping.integration import ScrapingIntegration

# Create integration
integration = ScrapingIntegration(llm=your_llm)

# Scrape and get documents ready for indexing
documents = await integration.scrape_to_documents(
    urls=["https://docs.example.com"],
    min_quality_score=0.5
)

# Add to your KnowledgeAgent's vector store
for doc in documents:
    knowledge_agent.add_documents([doc["content"]], [doc["metadata"]])
```

### Method 2: Direct KnowledgeAgent Integration

```python
from rsagenticai_scraping.integration import create_knowledge_agent_with_scraping

# Creates agent and scrapes URLs automatically
agent = create_knowledge_agent_with_scraping(
    agent_name="docs_expert",
    config={"persona": "Documentation Expert"},
    llm=your_llm,
    urls=["https://docs.example.com"],
    auto_scrape=True
)

# Agent is ready with scraped content
answer = agent.run("How do I use the API?")
```

### Method 3: Legacy Integration

```python
# In rsagenticai
from rsagenticai_agents import KnowledgeAgent

agent = KnowledgeAgent(config={
    'rag': {
        'websites': ['https://docs.example.com'],
        'use_advanced_scraping': True,
        'site_type': 'api_documentation'
    }
})
```

## Content Store

Manage scraped content with persistence and deduplication:

```python
from rsagenticai_scraping import ContentStore

# Create store with persistence
store = ContentStore(persist_dir="./scraped_data")

# Add content from scraping results
for result in scraping_results:
    store.add_from_page_result(result)

# Filter by quality
high_quality = store.filter(min_quality_score=0.7)

# Export for vector indexing
documents = store.to_documents(min_quality_score=0.5)
```

## Standalone Usage

Can also be used independently of RSAgenticAI:

```python
from rsagenticai_scraping import ScrapingAgent, ContentStore

# Scrape with AI agent
agent = ScrapingAgent()
plan = await agent.create_plan(['https://example.com'])
results = await agent.execute_plan()

# Store results
store = ContentStore()
for page in results['results']:
    store.add_from_page_result(page)

# Get documents for your own vector store
docs = store.to_documents()
```

## License

MIT License

## Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.
