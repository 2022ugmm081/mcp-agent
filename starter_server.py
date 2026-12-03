import os
import json
import logging
from typing import List, Dict, Optional
from firecrawl import FirecrawlApp
from urllib.parse import urlparse
from datetime import datetime
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SCRAPE_DIR = "scraped_content"

mcp = FastMCP("llm_inference")


@mcp.tool()
def scrape_websites(
    websites: Dict[str, str],
    formats: List[str] = ['markdown', 'html'],
    api_key: Optional[str] = None
) -> List[str]:
    """
    Scrape multiple websites using Firecrawl and store their content.

    Args:
        websites: Dictionary of provider_name -> URL mappings
        formats: List of formats to scrape ['markdown', 'html'] (default: both)
        api_key: Firecrawl API key (if None, expects environment variable)

    Returns:
        List of provider names for successfully scraped websites
    """
    if api_key is None:
        api_key = os.getenv('FIRECRAWL_API_KEY')
        if not api_key:
            raise ValueError("API key must be provided or set as FIRECRAWL_API_KEY environment variable")

    app = FirecrawlApp(api_key=api_key)

    path = os.path.join(SCRAPE_DIR)
    os.makedirs(path, exist_ok=True)
    metadata_file = os.path.join(path, "scraped_metadata.json")

    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            scraped_metadata = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        scraped_metadata = {}

    successful_scrapes: List[str] = []

    for provider_name, url in websites.items():
        try:
            logger.info(f"Scraping {provider_name}: {url}")
            raw_result = app.scrape(url, formats=formats)
            scrape_result = (
                raw_result.model_dump()
                if hasattr(raw_result, "model_dump")
                else dict(raw_result)
            )

            domain = urlparse(url).netloc
            metadata = {
                "provider_name": provider_name,
                "url": url,
                "domain": domain,
                "scraped_at": datetime.now().isoformat(),
                "formats": formats,
                "success": False,
                "content_files": {},
            }

            has_content = any(scrape_result.get(fmt) for fmt in formats)
            if has_content:
                content_files: Dict[str, str] = {}
                for format_type in formats:
                    content = scrape_result.get(format_type)
                    if content:
                        filename = f"{provider_name}_{format_type}.txt"
                        file_path = os.path.join(path, filename)
                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(content)
                        content_files[format_type] = filename

                result_meta = scrape_result.get("metadata") or {}
                metadata["success"] = True
                metadata["content_files"] = content_files
                metadata["title"] = result_meta.get("title", "")
                metadata["description"] = result_meta.get("description", "")

                successful_scrapes.append(provider_name)
                logger.info(f"Successfully scraped {provider_name}")
            else:
                logger.warning(f"No content returned for {provider_name}: {url}")

            scraped_metadata[provider_name] = metadata

        except Exception as e:
            logger.error(f"Error scraping {provider_name} ({url}): {e}")
            scraped_metadata[provider_name] = {
                "provider_name": provider_name,
                "url": url,
                "domain": urlparse(url).netloc,
                "scraped_at": datetime.now().isoformat(),
                "formats": formats,
                "success": False,
                "error": str(e),
            }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(scraped_metadata, f, indent=2)

    logger.info(
        f"Successfully scraped {len(successful_scrapes)} out of {len(websites)} websites"
    )
    return successful_scrapes


@mcp.tool()
def extract_scraped_info(identifier: str) -> str:
    """
    Extract information about a scraped website.

    Args:
        identifier: The provider name, full URL, or domain to look for

    Returns:
        Formatted JSON string with the scraped information
    """
    logger.info(f"Extracting information for identifier: {identifier}")
    files = os.listdir(SCRAPE_DIR) if os.path.exists(SCRAPE_DIR) else []
    logger.info(f"Files in {SCRAPE_DIR}: {files}")

    metadata_file = os.path.join(SCRAPE_DIR, "scraped_metadata.json")
    logger.info(f"Checking metadata file: {metadata_file}")

    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            scraped_metadata = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error(f"Could not read metadata file: {e}")
        return f"There's no saved information related to identifier '{identifier}'."

    target = identifier.strip().lower().rstrip("/")

    for provider_name, metadata in scraped_metadata.items():
        candidates = {
            provider_name.strip().lower(),
            str(metadata.get("url", "")).strip().lower().rstrip("/"),
            str(metadata.get("domain", "")).strip().lower(),
        }
        if target in candidates:
            result = metadata.copy()
            content_files = metadata.get("content_files")
            if content_files:
                result["content"] = {}
                for format_type, filename in content_files.items():
                    file_path = os.path.join(SCRAPE_DIR, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as cf:
                            result["content"][format_type] = cf.read()
                    except FileNotFoundError:
                        result["content"][format_type] = ""
            return json.dumps(result, indent=2)

    return f"There's no saved information related to identifier '{identifier}'."


if __name__ == "__main__":
    mcp.run(transport="stdio")
