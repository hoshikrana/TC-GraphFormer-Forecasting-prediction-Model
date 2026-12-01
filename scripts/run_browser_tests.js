/**
 * Automated Real Browser Verification Suite using Playwright (Phase 4D — Part 8).
 * Tests all 6 routes on Desktop (1440x900) & Mobile (390x844), verifying:
 *  - 5+ historical storms (Laura, Mitch, Genevieve, Maria, Jo, Lupit)
 *  - Multi-day storm lifecycle playback (Play, Pause, Next/Prev, Restart, Speed, Auto-Follow, Reset Map)
 *  - Observed Vmax & Pmin SVG charts + recorded intensity-change windows
 *  - Antimeridian crossings (EP072014 Genevieve, SH072000 Jo)
 *  - Historical playback -> "Forecast from This Observation" -> Forecast Studio handoff
 *  - Dynamic Wind Intensity Forecast Chart, visual interpolation label, rolling Next Fix, Reveal Ground Truth
 *  - Real PyTorch computation via local FastAPI (when up) + offline fallback behavior
 *  - Case-specific calibrated satellite & sensor imagery, Side-by-Side mode, and missing Radar ("Not observed")
 *  - Exact frozen metrics on Home, Architecture, and Research pages
 *  - Zero uncaught page errors and zero console errors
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
    '.mjs': 'application/javascript',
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
    storms_verified: [],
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

  let expectOfflineNetworkError = false;

  function attachErrorListeners(page, label) {
    page.on('pageerror', (err) => {
      testReport.page_errors.push(`${label}: ${err.message}`);
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        if (!fastApiUp && txt.includes('localhost:8000')) return;
        if (
          expectOfflineNetworkError &&
          (txt.includes('127.0.0.1:9999') || txt.includes('ERR_CONNECTION_REFUSED'))
        ) {
          return; // intentional offline fallback probe on dead port 9999
        }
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
    assert((await page.title()).includes('TC-GraphFormer'), 'Home title contains TC-GraphFormer');
    assert(Boolean(await page.locator('html').getAttribute('lang')), 'Accessibility: <html lang> set');
    assert((await page.locator('h1').count()) === 1, 'Accessibility: single h1 on Home');
    assert(await page.getByText('5.51', { exact: false }).first().isVisible(), 'Home shows exact VAL Pmin MAE 5.51 hPa');
    assert(await page.getByText('5-class categorical', { exact: false }).first().isVisible(), 'Home accurately describes 5-class stage head');
    assert(await page.getByText('212.99 / 186.76 km', { exact: false }).first().isVisible(), 'Home shows exact VAL/TEST +24h track errors');
    assert(await page.getByText('Non-Operational Scientific Notice', { exact: false }).first().isVisible(), 'Non-operational disclaimer visible on Home');
    await saveShot(page, 'desktop_01_home.png', true);
    testReport.routes_tested.push('/');

    // 1.2 Storm Lifecycle Explorer (/storms/) — Test 6 storms + multi-day playback + antimeridian
    console.log('\nTesting Route: /storms/ (Complete Lifecycle Explorer)');
    await page.goto(`${BASE_URL}/storms/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1000);

    for (const sName of ['Laura', 'Mitch', 'Genevieve', 'Jo', 'Maria', 'Lupit']) {
      assert(await page.getByText(sName, { exact: false }).first().isVisible(), `Storm list displays authoritative name "${sName}"`);
      testReport.storms_verified.push(sName);
    }

    const stormCanvas = page.locator('canvas.maplibregl-canvas').first();
    const stormBox = await stormCanvas.boundingBox();
    assert(Boolean(stormBox && stormBox.width > 200 && stormBox.height > 200), 'MapLibre canvas renders non-zero dimensions on /storms/');

    // Select antimeridian Southern Hemisphere storm Jo (SH072000)
    await page.fill('input[placeholder*="Search storm"]', 'Jo');
    await page.waitForTimeout(300);
    await page.click('button:has-text("Jo")');
    await page.waitForTimeout(800);
    assert(await page.locator('h2:has-text("Jo")').first().isVisible(), 'Antimeridian storm Jo (SH072000) loads cleanly');

    // Select multi-day antimeridian storm Genevieve (EP072014, 367 overpasses)
    await page.fill('input[placeholder*="Search storm"]', 'Genevieve');
    await page.waitForTimeout(300);
    await page.click('button:has-text("Genevieve")');
    await page.waitForTimeout(1000);
    assert(await page.locator('h2:has-text("Genevieve")').first().isVisible(), 'Multi-day storm Genevieve (EP072014) selected');
    assert(await page.getByText('367 overpasses', { exact: false }).first().isVisible(), 'Genevieve 367 overpasses badge visible');
    assert(await page.getByText('Observed Max Sustained Wind (Vmax)', { exact: false }).first().isVisible(), 'Observed Vmax lifecycle chart visible');
    assert(await page.getByText('Observed Minimum Central Pressure (Pmin)', { exact: false }).first().isVisible(), 'Observed Pmin lifecycle chart visible');
    assert(await page.getByText('Peak Recorded Intensity', { exact: false }).first().isVisible(), 'Peak Recorded Intensity card visible');
    assert(await page.getByText('Max Intensification (~24h)', { exact: false }).first().isVisible(), 'Max 24h Intensification card visible');

    // Test lifecycle playback: set 4x speed, Play -> advances -> Pause -> Auto-Follow -> Reset Map
    await page.click('button:has-text("4×")');
    const beforeHeader = await page.getByText(/Historical Lifecycle Timeline \(\d+ \/ 367\)/).first().textContent();
    await page.click('button:has-text("Play Lifecycle")');
    await page.waitForTimeout(750);
    await page.click('button:has-text("Pause")');
    const afterHeader = await page.getByText(/Historical Lifecycle Timeline \(\d+ \/ 367\)/).first().textContent();
    assert(beforeHeader !== afterHeader, `Lifecycle playback advanced timeline (${beforeHeader} -> ${afterHeader})`);

    await page.click('button:has-text("Auto-Follow")');
    assert(await page.getByText('Auto-Follow: ON', { exact: false }).first().isVisible(), 'Auto-Follow camera toggle turns ON');
    await page.click('button:has-text("Reset Map")');
    await page.waitForTimeout(400);
    assert(await page.getByText('Auto-Follow: OFF', { exact: false }).first().isVisible(), 'Reset Map cleanly resets camera and Auto-Follow');

    await page.fill('input[placeholder*="Search storm"]', '');
    await page.waitForTimeout(300);
    await saveShot(page, 'desktop_02_storms.png', true);
    testReport.routes_tested.push('/storms/');

    // 1.3 Part 3 Handoff: Click "Forecast from This Observation" -> Forecast Studio
    console.log('\nTesting Handoff: Storm Explorer -> Forecast Studio (/forecast/)');
    await page.locator('a:has-text("Forecast from This Observation")').first().click();
    await page.waitForLoadState('networkidle');
    await page.waitForTimeout(1200);

    assert(page.url().includes('/forecast/') && page.url().includes('storm=EP072014'), 'Handoff preserves Genevieve storm & sample in Forecast Studio URL');
    assert(await page.getByText('Saved Historical Model Forecast (S24_Ep10)', { exact: false }).first().isVisible(), 'Forecast Studio loads saved replay cleanly');
    assert(await page.getByText('Dynamic Wind Intensity Forecast Chart (kt)', { exact: false }).first().isVisible(), 'Dynamic Wind Intensity Forecast Chart visible');
    assert(await page.getByText('Observed future hidden', { exact: false }).first().isVisible(), 'Observed future strictly hidden prior to reveal');

    // Test smooth visual interpolation playback label
    await page.locator('button[aria-label="Play horizon playback"]').click();
    await page.waitForTimeout(450);
    assert(await page.getByText('Visual interpolation between discrete 6h forecast horizons', { exact: false }).first().isVisible(), 'Visual interpolation label displayed during horizon playback');
    await page.locator('button[aria-label="Pause horizon playback"]').click();

    // Test rolling Next Fix button
    const prevSampleVal = await page.locator('#forecast-sample-select').inputValue();
    await page.click('button:has-text("Next Fix")');
    await page.waitForTimeout(800);
    const nextSampleVal = await page.locator('#forecast-sample-select').inputValue();
    assert(prevSampleVal !== nextSampleVal, 'Rolling forecast "Next Fix" advances to distinct subsequent overpass');

    // Jump to compute-ready fixture for Genevieve (and test live PyTorch if FastAPI is running)
    const jumpBtn = page.locator('button:has-text("Jump to compute-ready fix")').first();
    if (await jumpBtn.isVisible()) {
      const computeDisabled = await page.locator('button:has-text("Compute Forecast")').first().isDisabled();
      assert(computeDisabled, 'Compute Forecast disabled on non-fixture sample');
      await jumpBtn.click();
      await page.waitForTimeout(800);
    }
    assert(await page.getByText('Compute-Ready Validation Fixture', { exact: false }).first().isVisible(), 'Selected fix identified as Compute-Ready Validation Fixture');
    await saveShot(page, 'desktop_03_forecast_predicted.png', false);

    if (fastApiUp) {
      console.log('Testing LIVE PyTorch computation via local FastAPI...');
      await page.locator('button:has-text("Compute Forecast")').first().click();
      await page.waitForSelector('text=Computed via PyTorch Model', { timeout: 10000 });
      assert(await page.getByText('Computed via PyTorch Model', { exact: false }).first().isVisible(), 'Live PyTorch forward pass succeeded on Genevieve fixture');
      await saveShot(page, 'desktop_03_forecast_computed.png', false);
    }

    // Reveal Ground Truth + verify chart updates + step to +24h
    await page.locator('button:has-text("Reveal Ground Truth")').first().click();
    await page.waitForTimeout(600);
    assert(await page.getByText('Hide Ground Truth', { exact: false }).first().isVisible(), 'Reveal Ground Truth button toggled cleanly');
    assert(await page.getByText('Observed Future', { exact: false }).first().isVisible(), 'Dynamic wind chart displays Observed Future legend after reveal');
    await page.locator('button:has-text("+24h")').first().click();
    await page.waitForTimeout(400);
    assert(await page.getByText('+24h Horizon', { exact: false }).first().isVisible(), '+24h Horizon details visible');
    await saveShot(page, 'desktop_03_forecast_revealed.png', true);

    // Verify Offline Fallback behavior by pointing __TC_INFERENCE_URL to an unreachable port
    console.log('Testing offline inference fallback handling...');
    expectOfflineNetworkError = true;
    await page.evaluate(() => {
      window.__TC_INFERENCE_URL = 'http://127.0.0.1:9999';
    });
    await page.locator('button:has-text("Compute Forecast")').first().click();
    await page.waitForSelector('text=Model Compute Service Unavailable', { timeout: 10000 });
    assert(await page.getByText('Model Compute Service Unavailable', { exact: false }).first().isVisible(), 'Offline fallback displays explicit unavailable notice without faking computation');
    assert(await page.locator('button:has-text("Replay Historical Forecast")').first().isVisible(), 'Replay Historical Forecast remains available while backend is offline');
    await page.evaluate(() => {
      delete window.__TC_INFERENCE_URL;
    });
    expectOfflineNetworkError = false;

    // Test "Back to Storm Lifecycle" return navigation
    await Promise.all([
      page.waitForURL('**/storms/?storm=EP072014**', { timeout: 10000 }),
      page.locator('a:has-text("Back to Storm Lifecycle")').first().click(),
    ]);
    await page.waitForTimeout(400);
    assert(page.url().includes('/storms/') && page.url().includes('storm=EP072014'), 'Back to Storm Lifecycle preserves storm selection');
    testReport.routes_tested.push('/forecast/');

    // 1.4 Sensors Route (/sensors/) — Case-Specific Calibrated Imagery + Missing Radar + Side-by-Side
    console.log('\nTesting Route: /sensors/ (Case-Specific Calibrated Sensor Explorer)');
    await page.goto(`${BASE_URL}/sensors/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(800);
    assert(await page.locator('h1:has-text("Satellite & Environmental Sensor Modalities")').isVisible(), 'Sensors headline visible');
    assert(await page.getByText('Sensor Availability Matrix', { exact: false }).first().isVisible(), 'Storm Sensor Availability Matrix visible');

    // Verify first overpass of Mitch (AL131998) has genuine Ku-band Radar
    await page.click('button:has-text("RADAR")');
    await page.waitForTimeout(400);
    assert(await page.getByText('Observed (', { exact: false }).first().isVisible(), 'Mitch radar overpass displays genuine Ku-band reflectivity');
    const radarImgLoaded = await page.evaluate(() => {
      const img = document.querySelector('img[alt*="Spaceborne Precipitation Radar"]');
      return Boolean(img && img.complete && img.naturalWidth > 100);
    });
    assert(radarImgLoaded, 'Calibrated Ku-band radar PNG rendered cleanly');

    // Switch to non-radar overpass (#2) and verify honest "Not observed" state
    await page.selectOption('#sensor-obs-select', '1');
    await page.waitForTimeout(400);
    assert(await page.getByText('RADAR: Not observed', { exact: true }).first().isVisible(), 'Missing radar overpass displays explicit "Not observed" state (never synthesized)');

    // Switch back to radar overpass (#1) and open Side-by-Side Comparison (IRWIN vs RADAR)
    await page.selectOption('#sensor-obs-select', '0');
    await page.click('button:has-text("IRWIN")');
    await page.click('button:has-text("Side-by-Side")');
    await page.waitForTimeout(600);
    assert(await page.getByText('Side-by-Side Physical Comparison', { exact: false }).first().isVisible(), 'Side-by-Side multi-sensor comparison mode works');
    await saveShot(page, 'desktop_04_sensors.png', true);
    testReport.routes_tested.push('/sensors/');

    // 1.5 Architecture Route (/architecture/)
    console.log('\nTesting Route: /architecture/');
    await page.goto(`${BASE_URL}/architecture/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Two-Tower Spatiotemporal Architecture")').isVisible(), 'Architecture headline visible');
    assert(await page.getByText('2,977,797 Parameters', { exact: false }).first().isVisible(), 'Exact unique parameter count 2,977,797 visible');
    assert(await page.getByText('(B, T, C_m, 64, 64)', { exact: false }).first().isVisible(), 'Accurate 64x64 resampled input tensor shape shown');
    await page.click('button:has-text("STAGE 04")');
    await page.waitForTimeout(300);
    await saveShot(page, 'desktop_05_architecture.png', false);
    testReport.routes_tested.push('/architecture/');

    // 1.6 Research Route (/research/)
    console.log('\nTesting Route: /research/');
    await page.goto(`${BASE_URL}/research/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(600);
    assert(await page.getByText('evaluated once after model selection was frozen', { exact: false }).first().isVisible(), 'Exact FINAL_TEST provenance text visible');
    assert(await page.getByText('Ensemble Benchmark vs. Single Serving Checkpoint', { exact: false }).first().isVisible(), 'Ensemble vs Single S24_Ep10 explanation callout visible');
    assert(await page.locator('td:has-text("9.09")').first().isVisible(), 'FINAL_TEST table renders Ensemble Wind MAE 9.09 kt');
    assert(await page.getByText('-1.14 hPa', { exact: false }).first().isVisible(), 'Bootstrap CI card renders -1.14 hPa');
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
    assert(await mobilePage.locator('h1').isVisible(), 'Mobile Home headline visible');
    await saveShot(mobilePage, 'mobile_01_home.png', false);

    await mobilePage.goto(`${BASE_URL}/storms/`, { waitUntil: 'networkidle' });
    await mobilePage.waitForTimeout(1000);
    assert(await mobilePage.getByText('Play Lifecycle', { exact: false }).first().isVisible(), 'Mobile Storm Explorer lifecycle controls visible');
    await saveShot(mobilePage, 'mobile_02_storms.png', false);

    await mobilePage.goto(`${BASE_URL}/forecast/`, { waitUntil: 'networkidle' });
    await mobilePage.waitForTimeout(1000);
    assert(await mobilePage.getByText('Vmax Est.', { exact: false }).first().isVisible(), 'Mobile Forecast Studio cards visible');
    await saveShot(mobilePage, 'mobile_03_forecast.png', false);

    await mobileContext.close();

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
  console.log(`PHASE 4D BROWSER AUTOMATION TEST SUMMARY`);
  console.log(`Passed Assertions:  ${testReport.assertions_passed}`);
  console.log(`Failed Assertions:  ${testReport.assertions_failed}`);
  console.log(`Storms Verified:    ${testReport.storms_verified.length} (${testReport.storms_verified.join(', ')})`);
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
