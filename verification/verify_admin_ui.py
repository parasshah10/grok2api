import asyncio
from playwright.sync_api import sync_playwright, expect

def test_admin_settings(page):
    # 1. Login
    page.goto("http://localhost:8001/login")
    page.fill("input[name='username']", "admin")
    page.fill("input[name='password']", "admin")
    page.click("button[type='submit']")

    # Wait for navigation to /manage
    page.wait_for_url("**/manage")

    # 2. Switch to Settings tab
    page.click("#tabSettings")

    # 3. Check for Enable Thinking setting
    # It should be in the Grok Settings section
    # We verify the label and the select element
    enable_thinking_label = page.get_by_text("Enable Thinking")
    expect(enable_thinking_label).to_be_visible()

    enable_thinking_select = page.locator("#cfgEnableThinking")
    expect(enable_thinking_select).to_be_visible()

    # Verify default value is 'true' (On) as per our backend logic
    # Wait for settings to load (loadSettings is async)
    page.wait_for_timeout(2000)
    expect(enable_thinking_select).to_have_value("true")

    # 4. Take screenshot
    page.screenshot(path="/home/jules/verification/admin_settings_thinking.png", full_page=True)
    print("Screenshot taken: /home/jules/verification/admin_settings_thinking.png")

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        try:
            test_admin_settings(page)
        except Exception as e:
            print(f"Error: {e}")
        finally:
            browser.close()
