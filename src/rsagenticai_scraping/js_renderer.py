"""
Enhanced JavaScript rendering for dynamic content
"""
from typing import Dict, List, Any, Optional
import time
import asyncio

class JSRenderer:
    """Handles JavaScript-heavy pages with multiple rendering strategies"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.render_timeout = self.config.get('render_timeout', 30)
        self.wait_for_selectors = self.config.get('wait_for_selectors', [])
        self.headless = self.config.get('headless', True)
        
    async def render_page_async(self, url: str) -> Dict[str, Any]:
        """Render JavaScript page with Playwright (preferred)"""
        try:
            from playwright.async_api import async_playwright
            
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                page = await browser.new_page()
                
                # Navigate and wait for load
                await page.goto(url, wait_until='networkidle')
                
                # Wait for specific selectors if configured
                for selector in self.wait_for_selectors:
                    try:
                        await page.wait_for_selector(selector, timeout=5000)
                    except:
                        continue  # Selector not found, continue
                
                # Additional wait for dynamic content
                await page.wait_for_timeout(2000)
                
                # Extract content
                content = await page.content()
                title = await page.title()
                
                await browser.close()
                
                return {
                    'html': content,
                    'title': title,
                    'rendered_with': 'playwright',
                    'success': True
                }
                
        except ImportError:
            return await self._fallback_selenium(url)
        except Exception as e:
            return {'error': f'Playwright failed: {e}', 'success': False}
    
    async def _fallback_selenium(self, url: str) -> Dict[str, Any]:
        """Fallback to Selenium if Playwright unavailable"""
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            
            options = Options()
            if self.headless:
                options.add_argument('--headless')
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            
            driver = webdriver.Chrome(options=options)
            driver.set_page_load_timeout(self.render_timeout)
            
            # Load page
            driver.get(url)
            
            # Wait for selectors
            wait = WebDriverWait(driver, 10)
            for selector in self.wait_for_selectors:
                try:
                    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
                except:
                    continue
            
            # Additional wait
            time.sleep(2)
            
            html = driver.page_source
            title = driver.title
            
            driver.quit()
            
            return {
                'html': html,
                'title': title,
                'rendered_with': 'selenium',
                'success': True
            }
            
        except ImportError:
            return {'error': 'No JS renderer available (install playwright or selenium)', 'success': False}
        except Exception as e:
            return {'error': f'Selenium failed: {e}', 'success': False}
    
    def detect_spa_patterns(self, html: str) -> Dict[str, Any]:
        """Detect if page is a Single Page Application"""
        spa_indicators = {
            'react': ['react', 'reactdom', '__react'],
            'vue': ['vue.js', '__vue__', 'v-'],
            'angular': ['ng-app', 'angular', '__ng'],
            'spa_general': ['app.js', 'bundle.js', 'main.js']
        }
        
        html_lower = html.lower()
        detected = {}
        
        for framework, patterns in spa_indicators.items():
            detected[framework] = any(pattern in html_lower for pattern in patterns)
        
        is_spa = any(detected.values())
        
        return {
            'is_spa': is_spa,
            'frameworks': detected,
            'needs_js_rendering': is_spa or 'loading' in html_lower or len(html) < 1000
        }