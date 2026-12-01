/**
 * Automated Real Browser Verification Suite using Playwright (Phase 2.5B / 4C).
 * Verifies all 6 routes on Desktop (1440x900) & Mobile (390x844),
 * browser console errors, accessibility basics, MapLibre geographic rendering,
 * antimeridian storms (Genevieve, Jo), Phase 4B Replay vs Compute UX,
 * live local FastAPI computation (when running), and frozen FINAL_TEST benchmarks.
 */

const http = require('http');
const fs = require('fs');
const path = require('path');

const ROOT_DIR = process.cwd();
const { chromium } = require(path.join(ROOT_DIR, 'web', 'node_modules', 'playwright'));

const PORT = 3333;
const BASE_URL = `http://localhost:${PORT}`;
const OUT_DIR = path.join(ROOT_DIR, 'web', 'out');
const SCREENSHOT_DIR = path.join(ROOT_DIR, 'reports', 'browser');

fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

function createStaticServer() {
  const MIME_TYPES = {
    '.html': 'text/html',
    '.js': 'application/javascript',
    '.css': 'text/css',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.pdf': 'application/pdf',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff2': 'font/woff2',
    '.txt': 'text/plain',
  };

  return http.createServer((req, res) => {
    const cleanUrl = (req.url || '/').split('?')[0];
    let filePath = path.join(OUT_DIR, cleanUrl === '/' ? 'index.html' : cleanUrl);
    if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
      filePath = path.join(filePath, 'index.html');
    }
    if (!fs.existsSync(filePath) && !path.extname(filePath)) {
      const alt = `${filePath}.html`;
      if (fs.existsSync(alt)) filePath = alt;
    }

    if (!fs.existsSync(filePath)) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });
}

async function isLocalFastApiRunning() {
  return new Promise((resolve) => {
    const req = http.get('http://127.0.0.1:8000/health', { timeout: 1500 }, (res) => {
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function runTests() {
  const server = createStaticServer();
  await new Promise((resolve) => server.listen(PORT, resolve));
  console.log(`[SERVER] Serving static export at ${BASE_URL}`);

  const fastApiUp = await isLocalFastApiRunning();
  console.log(`[BACKEND] Local FastAPI (localhost:8000) detected: ${fastApiUp}`);

  let browser;
  try {
    browser = await chromium.launch({ channel: 'msedge', headless: true });
    console.log('[BROWSER] Launched Microsoft Edge headless browser.');
  } catch {
    browser = await chromium.launch({ headless: true });
    console.log('[BROWSER] Launched Chromium headless browser.');
  }

  const testReport = {
    timestamp: new Date().toISOString(),
    fastapi_live_tested: fastApiUp,
    routes_tested: [],
    screenshots_captured: [],
    console_errors: [],
    page_errors: [],
    assertions_passed: 0,
    assertions_failed: 0,
    failures: [],
  };

  function assert(condition, description) {
    if (condition) {
      testReport.assertions_passed++;
      console.log(`  ✓ [PASS] ${description}`);
    } else {
      testReport.assertions_failed++;
      testReport.failures.push(description);
      console.error(`  ✗ [FAIL] ${description}`);
    }
  }

  function attachErrorListeners(page, label) {
    page.on('pageerror', (err) => {
      testReport.page_errors.push(`${label}: ${err.message}`);
    });
    page.on('response', (res) => {
      if (res.status() >= 400) {
        const u = res.url();
        if (!fastApiUp && u.includes('localhost:8000')) return;
        console.warn(`  [HTTP ${res.status()}] ${u}`);
      }
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        // Ignore expected offline probe when local FastAPI is not running
        if (!fastApiUp && txt.includes('localhost:8000')) return;
        // Ignore external Carto map tile network errors in offline sandboxes
        if (txt.includes('basemaps.cartocdn.com')) return;
        testReport.console_errors.push(`${label}: ${txt}`);
      }
    });
  }

  async function saveShot(page, filename, fullPage = false) {
    const absPath = path.join(SCREENSHOT_DIR, filename);
    await page.screenshot({ path: absPath, fullPage });
    testReport.screenshots_captured.push(`reports/browser/${filename}`);
  }

  try {
    // =========================================================================
    // 1. DESKTOP TESTS (1440 x 900)
    // =========================================================================
    console.log('\n--- EXECUTING DESKTOP BROWSER TESTS (1440x900) ---');
    const desktopContext = await browser.newContext({
      viewport: { width: 1440, height: 900 },
    });
    const page = await desktopContext.newPage();
    attachErrorListeners(page, 'desktop');

    // 1.1 Home Route (/)
    console.log('\nTesting Route: /');
    await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    const homeTitle = await page.title();
    assert(homeTitle.includes('TC-GraphFormer'), 'Home page title contains TC-GraphFormer');
    const htmlLang = await page.locator('html').getAttribute('lang');
    assert(Boolean(htmlLang), 'Accessibility: <html lang> attribute is set');
    assert((await page.locator('h1').count()) === 1, 'Accessibility: single h1 on Home');
    assert(await page.getByText('109', { exact: true }).first().isVisible(), 'Total storms metric 109 visible');
    assert(await page.getByText('13,789', { exact: false }).first().isVisible(), 'Observation count 13,789 visible');
    assert(await page.getByText('Non-Operational Scientific Notice', { exact: false }).first().isVisible(), 'Scientific disclaimer visible');
    await saveShot(page, 'desktop_01_home.png', true);
    testReport.routes_tested.push('/');

    // 1.2 Storms Route (/storms/)
    console.log('\nTesting Route: /storms/');
    await page.goto(`${BASE_URL}/storms/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1000);
    assert(await page.getByText('Laura', { exact: false }).first().isVisible(), 'Corrected storm name "Laura" (AL122008) visible');
    assert(await page.getByText('Virgil', { exact: false }).first().isVisible(), 'Corrected storm name "Virgil" (WP191999) visible');
    assert(await page.getByText('Jo', { exact: false }).first().isVisible(), 'Corrected storm name "Jo" (SH072000) visible');

    // Geographic canvas check
    const stormCanvas = page.locator('canvas.maplibregl-canvas').first();
    const stormBox = await stormCanvas.boundingBox();
    assert(Boolean(stormBox && stormBox.width > 200 && stormBox.height > 200), 'MapLibre geographic canvas renders non-zero dimensions on /storms/');

    // Search Filter: Genevieve (antimeridian storm)
    await page.fill('input[placeholder*="Search storm"]', 'Genevieve');
    await page.waitForTimeout(400);
    assert(await page.getByText('Genevieve', { exact: false }).first().isVisible(), 'Genevieve visible after search filter');
    assert((await page.locator('div.space-y-2 button:has-text("Laura")').count()) === 0, 'Laura filtered out by search');
    await page.click('button:has-text("Genevieve")');
    await page.waitForTimeout(1000);
    assert(await page.locator('h2:has-text("Genevieve")').first().isVisible(), 'Selected storm header displays Genevieve');
    assert(await page.getByText('367 overpasses', { exact: false }).first().isVisible(), 'Genevieve overpass count (367) visible');
    await page.fill('input[placeholder*="Search storm"]', '');
    await page.waitForTimeout(400);
    await saveShot(page, 'desktop_02_storms.png', false);
    testReport.routes_tested.push('/storms/');

    // 1.3 Forecast Studio Route (/forecast/)
    console.log('\nTesting Route: /forecast/');
    await page.goto(`${BASE_URL}/forecast/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1200);
    assert(await page.getByText('Saved Historical Model Forecast (S24_Ep10)', { exact: false }).first().isVisible(), 'Badge states "Saved Historical Model Forecast (S24_Ep10)"');
    assert(await page.locator('button:has-text("Replay Historical Forecast")').first().isVisible(), 'Replay Historical Forecast button visible');
    assert(await page.getByText('Vmax Est.', { exact: false }).first().isVisible(), 'Vmax Est. card visible');
    assert(await page.getByText('Pmin Est. (+0h)', { exact: false }).first().isVisible(), 'Pmin Est. (+0h) card visible');
    assert(await page.getByText('Uncalibrated model output; not an operational probability', { exact: false }).first().isVisible(), 'Uncalibrated RI notice visible');

    // Geographic canvas check on /forecast/
    const fcCanvas = page.locator('canvas.maplibregl-canvas').first();
    const fcBox = await fcCanvas.boundingBox();
    assert(Boolean(fcBox && fcBox.width > 200 && fcBox.height > 200), 'MapLibre geographic canvas renders non-zero dimensions on /forecast/');

    // Accessibility: labeled selects
    assert(await page.locator('label[for="forecast-storm-select"]').isVisible(), 'Accessibility: Storm dropdown has associated label');
    assert(await page.locator('label[for="forecast-sample-select"]').isVisible(), 'Accessibility: Sample dropdown has associated label');

    // Phase 4B: Verify unsupported sample disables Compute Forecast and offers jump button
    const jumpBtn = page.locator('button:has-text("Jump to compute-ready fix")').first();
    if (await jumpBtn.isVisible()) {
      const computeBtnDisabled = await page.locator('button:has-text("Compute Forecast")').first().isDisabled();
      assert(computeBtnDisabled, 'Phase 4B: Compute Forecast is disabled on historical-replay-only sample');
      await jumpBtn.click();
      await page.waitForTimeout(800);
    }
    assert(await page.getByText('Compute-Ready Validation Fixture', { exact: false }).first().isVisible(), 'Phase 4B: Selected sample identified as Compute-Ready Validation Fixture');

    await saveShot(page, 'desktop_03_forecast_predicted.png', false);

    // Phase 4B/4C: Test REAL PyTorch computation if local FastAPI is up
    if (fastApiUp) {
      console.log('Testing LIVE PyTorch computation via local FastAPI...');
      const computeBtn = page.locator('button:has-text("Compute Forecast")').first();
      assert(!(await computeBtn.isDisabled()), 'Phase 4B: Compute Forecast button enabled for supported fixture');
      await computeBtn.click();
      await page.waitForSelector('text=Computed via PyTorch Model', { timeout: 10000 });
      assert(await page.getByText('Computed via PyTorch Model', { exact: false }).first().isVisible(), 'Phase 4B: Fresh PyTorch computation succeeded and badge updated');
      await saveShot(page, 'desktop_03_forecast_computed.png', false);
    }

    // Reveal Ground Truth toggle (strictly separate from prediction)
    const revealBtn = page.locator('button:has-text("Reveal Ground Truth")').first();
    assert(await revealBtn.isVisible(), 'Ground truth hidden prior to reveal');
    await revealBtn.click();
    await page.waitForTimeout(600);
    assert(await page.getByText('Hide Ground Truth', { exact: false }).first().isVisible(), 'Button toggles to Hide Ground Truth');

    // Horizon Stepper (+24h)
    await page.locator('button:has-text("+24h")').first().click();
    await page.waitForTimeout(400);
    assert(await page.getByText('+24h Horizon', { exact: false }).first().isVisible(), 'Horizon stepper displays +24h Horizon details');
    await saveShot(page, 'desktop_03_forecast_revealed.png', false);
    testReport.routes_tested.push('/forecast/');

    // 1.4 Sensors Route (/sensors/)
    console.log('\nTesting Route: /sensors/');
    await page.goto(`${BASE_URL}/sensors/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Satellite & Environmental Sensor Modalities")').isVisible(), 'Sensors page headline visible');
    assert(await page.getByText('Strict Physical Realism', { exact: false }).first().isVisible(), 'Sensors physical realism notice visible');
    await page.click('button:has-text("RADAR")');
    await page.waitForTimeout(400);
    assert(await page.locator('h2:has-text("Spaceborne Precipitation Radar (Ku)")').isVisible(), 'Radar tab displays Ku radar specs');
    await saveShot(page, 'desktop_04_sensors.png', false);
    testReport.routes_tested.push('/sensors/');

    // 1.5 Architecture Route (/architecture/)
    console.log('\nTesting Route: /architecture/');
    await page.goto(`${BASE_URL}/architecture/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Two-Tower Spatiotemporal Architecture")').isVisible(), 'Architecture headline visible');
    assert(await page.getByText('2,977,797 Parameters', { exact: false }).first().isVisible(), 'Exact unique parameter count (2,977,797) displayed');
    assert(await page.locator('a:has-text("Download Publication PDF")').isVisible(), 'Download Publication PDF link visible');
    await page.click('button:has-text("STAGE 04")');
    await page.waitForTimeout(400);
    assert(await page.locator('h3:has-text("Polar Spatial Graph Network")').isVisible(), 'Stage 04 details displayed');
    await saveShot(page, 'desktop_05_architecture.png', false);
    testReport.routes_tested.push('/architecture/');

    // 1.6 Research Route (/research/)
    console.log('\nTesting Route: /research/');
    await page.goto(`${BASE_URL}/research/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(600);
    assert(await page.locator('h1:has-text("Research Benchmarks & Scientific Claims Audit")').isVisible(), 'Research headline visible');
    assert(await page.getByText('evaluated once after model selection was frozen', { exact: false }).first().isVisible(), 'Exact FINAL_TEST provenance sentence displayed');
    // Verify real FINAL_TEST table values render (NOT dashes)
    assert(await page.locator('td:has-text("9.09")').first().isVisible(), 'FINAL_TEST table renders Ensemble Wind MAE 9.09 kt');
    assert(await page.locator('td:has-text("0.3222")').first().isVisible(), 'FINAL_TEST table renders Ensemble RI PR-AUC 0.3222');
    assert(await page.locator('td:has-text("186.76")').first().isVisible(), 'FINAL_TEST table renders Ensemble Track 24h 186.76 km');
    assert(await page.getByText('-1.14 hPa', { exact: false }).first().isVisible(), 'Bootstrap CI card renders exact Pressure delta -1.14 hPa');

    // Toggle to Validation Split and Generalization Gap
    await page.click('button:has-text("Validation Split")');
    await page.waitForTimeout(400);
    assert(await page.getByText('Task A: Intensity/Pressure Estimation', { exact: false }).first().isVisible(), 'VAL Task A header visible');
    assert(await page.locator('td:has-text("6.86")').first().isVisible(), 'VAL table renders Ensemble Wind MAE 6.86 kt');
    await page.click('button:has-text("Generalization Gap")');
    await page.waitForTimeout(400);
    assert(await page.locator('td:has-text("+2.23")').first().isVisible(), 'GAP table renders signed Wind MAE gap +2.23');

    // Switch back to FINAL_TEST for canonical screenshot
    await page.click('button:has-text("Held-Out Final Test")');
    await page.waitForTimeout(400);
    // Verify all images on /research/ have alt text
    const missingAlt = await page.evaluate(() => {
      const imgs = Array.from(document.querySelectorAll('img'));
      return imgs.filter((img) => !img.getAttribute('alt') || img.getAttribute('alt').trim() === '').length;
    });
    assert(missingAlt === 0, 'Accessibility: all images on /research/ have non-empty alt text');
    await saveShot(page, 'desktop_06_research.png', true);
    testReport.routes_tested.push('/research/');

    await desktopContext.close();

    // =========================================================================
    // 2. MOBILE TESTS (390 x 844 iPhone 14)
    // =========================================================================
    console.log('\n--- EXECUTING MOBILE BROWSER TESTS (390x844) ---');
    const mobileContext = await browser.newContext({
      viewport: { width: 390, height: 844 },
      isMobile: true,
      hasTouch: true,
    });
    const mobilePage = await mobileContext.newPage();
    attachErrorListeners(mobilePage, 'mobile');

    await mobilePage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    assert(await mobilePage.locator('h1').isVisible(), 'Mobile hero headline visible');
    const menuBtn = mobilePage.locator('button[aria-label="Toggle menu"]');
    if (await menuBtn.isVisible()) {
      await menuBtn.click();
      await mobilePage.waitForTimeout(400);
      assert(await mobilePage.locator('nav a:has-text("Storm Explorer")').isVisible(), 'Mobile menu drawer opened');
    }
    await saveShot(mobilePage, 'mobile_01_home.png', false);

    await mobilePage.goto(`${BASE_URL}/forecast/`, { waitUntil: 'networkidle' });
    await mobilePage.waitForTimeout(1000);
    assert(await mobilePage.getByText('Vmax Est.', { exact: false }).first().isVisible(), 'Mobile forecast diagnostic card visible');
    await saveShot(mobilePage, 'mobile_02_forecast.png', false);

    await mobileContext.close();

    // Console & Page error checks
    assert(testReport.page_errors.length === 0, `Zero uncaught page errors (found ${testReport.page_errors.length})`);
    assert(testReport.console_errors.length === 0, `Zero browser console errors (found ${testReport.console_errors.length})`);
  } catch (testErr) {
    console.error('[TEST SUITE ERROR]', testErr);
    testReport.failures.push(String(testErr));
    testReport.assertions_failed++;
  } finally {
    await browser.close();
    server.close();
    console.log('\n[SERVER] Test server closed.');
  }

  const reportPath = path.join(SCREENSHOT_DIR, 'browser_test_report.json');
  fs.writeFileSync(reportPath, JSON.stringify(testReport, null, 2), 'utf-8');
  console.log(`\n============================================================`);
  console.log(`BROWSER AUTOMATION TEST SUMMARY`);
  console.log(`Passed Assertions:  ${testReport.assertions_passed}`);
  console.log(`Failed Assertions:  ${testReport.assertions_failed}`);
  console.log(`Console Errors:     ${testReport.console_errors.length}`);
  console.log(`Page Errors:        ${testReport.page_errors.length}`);
  console.log(`Routes Tested:      ${testReport.routes_tested.length}`);
  console.log(`Screenshots Saved:  ${testReport.screenshots_captured.length}`);
  console.log(`============================================================\n`);

  if (testReport.assertions_failed > 0) {
    process.exit(1);
  }
}

runTests();
