import { chromium } from "playwright";

// 允許透過 GitHub Actions repository variable 覆寫網址；未設定時，
// 直接使用本專案目前部署在 Streamlit Community Cloud 的公開網址。
const appUrl =
  process.env.STREAMLIT_APP_URL ||
  "https://enterprise-knowledge-rag.streamlit.app/";
const parsedUrl = new URL(appUrl);

// 限制檢查目標為 HTTPS 的 Streamlit Community Cloud 網址，避免 workflow
// 因設定錯誤而對其他網站執行瀏覽器請求。
if (
  parsedUrl.protocol !== "https:" ||
  !parsedUrl.hostname.endsWith(".streamlit.app")
) {
  throw new Error("STREAMLIT_APP_URL 必須是 HTTPS 的 *.streamlit.app 網址");
}

const browser = await chromium.launch({ headless: true });

/**
 * 檢查 Streamlit 頁面中的所有 frame，找出指定 locator 是否已顯示。
 * Community Cloud 的休眠提示與實際 Streamlit app 可能位於不同 frame，
 * 因此必須逐一檢查，而不能只搜尋最外層頁面。
 */
async function findVisibleInFrames(page, locatorFactory) {
  for (const frame of page.frames()) {
    try {
      const locator = locatorFactory(frame);
      if ((await locator.count()) > 0 && (await locator.first().isVisible())) {
        return locator.first();
      }
    } catch {
      // 頁面載入或 iframe 更新期間可能暫時失效；下一輪會重新取得 frame。
    }
  }
  return null;
}

/**
 * 以短間隔輪詢 locator，等待冷啟動或喚醒後的 app 完成載入。
 * timeoutMs 是單一階段的上限，避免 workflow 無限等待。
 */
async function waitForVisible(page, locatorFactory, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const locator = await findVisibleInFrames(page, locatorFactory);
    if (locator) return locator;
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
  return null;
}

try {
  const page = await browser.newPage();
  page.setDefaultTimeout(15_000);

  // domcontentloaded 可在頁面已可檢查時繼續執行，不必等所有背景資源載完。
  const response = await page.goto(appUrl, {
    waitUntil: "domcontentloaded",
    timeout: 90_000,
  });
  if (response && response.status() >= 400) {
    throw new Error(`Streamlit 網站回傳 HTTP ${response.status()}`);
  }

  const wakeButton = (frame) =>
    frame.getByRole("button", { name: /yes,\s*get this app back up!?/i });
  const appHeading = (frame) =>
    frame.getByRole("heading", { name: "Enterprise RAG", exact: true });

  // 若 Community Cloud 顯示休眠頁，按下喚醒按鈕後等候 app 冷啟動。
  const sleepingButton = await waitForVisible(page, wakeButton, 12_000);
  if (sleepingButton) {
    console.log("偵測到 Streamlit app 休眠提示，正在喚醒。");
    await sleepingButton.click();
    const readyHeading = await waitForVisible(page, appHeading, 240_000);
    if (!readyHeading) {
      throw new Error("已送出喚醒請求，但 4 分鐘內未看到 Enterprise RAG 標題");
    }
    console.log("Streamlit app 已喚醒並顯示 Enterprise RAG。");
  } else {
    // 沒有休眠提示時仍確認 app 本身成功載入，避免只把 Cloud 外框當成正常。
    const readyHeading = await waitForVisible(page, appHeading, 60_000);
    if (!readyHeading) {
      const frameUrls = page.frames().map((frame) => frame.url()).join(", ");
      throw new Error(
        `找不到 Enterprise RAG 標題；頁面可能載入失敗。Frames: ${frameUrls}`,
      );
    }
    console.log("Streamlit app 正常運作，已確認 Enterprise RAG 標題。");
  }
} finally {
  // 不論檢查成功或拋出錯誤，都關閉瀏覽器以釋放 GitHub runner 資源。
  await browser.close();
}
