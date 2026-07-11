import sys, time
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8791/index.html"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(URL)
    page.wait_for_timeout(300)

    # --- Test 1: oversized image should end in "error" with a clear message ---
    page.locator("#fileInput").set_input_files("/home/claude/project/test-assets/sample_over_limit.jpg")
    page.wait_for_function(
        "document.getElementById('statusText').textContent.includes('ошибка')", timeout=15000
    )
    print("OVER_LIMIT_STATUS:", page.locator("#statusText").inner_text())

    # --- Test 2: cancel a task mid-flight using the public API directly ---
    result = page.evaluate(
        """
        async () => {
          const mod = await import('./src/task-api.js');
          const api = new mod.ImageEnhancerAPI({ workerUrl: new URL('./src/worker.js', location.href) });
          const resp = await fetch('/test-assets/sample_15mp.jpg');
          const blob = await resp.blob();
          const file = new File([blob], 'big.jpg', { type: 'image/jpeg' });

          const events = [];
          api.addEventListener('taskstatuschange', (e) => events.push({...e.detail}));

          const taskId = api.submitTask(file);
          // let it get into 'processing' with some progress, then cancel
          await new Promise(r => setTimeout(r, 120));
          const statusBeforeCancel = api.getTaskStatus(taskId);
          const cancelled = await api.cancelTask(taskId);
          const statusAfterCancel = api.getTaskStatus(taskId);

          let resultError = null;
          try { await api.getResult(taskId); } catch (e) { resultError = String(e.message || e); }

          return { taskId, statusBeforeCancel, cancelled, statusAfterCancel, resultError,
                   nEvents: events.length, statuses: events.map(e=>e.status) };
        }
        """
    )
    print("CANCEL_TEST:", result)
    print("PAGE_ERRORS:", errors)
    browser.close()
