/**
 * Automated Real Browser Test Suite using Playwright (Phase 2.5B).
 * Launches headless Chromium (Edge/Chrome channel), verifies all 6 routes,
 * user interactions, storm filtering, forecast timeline & reveal,
 * Genevieve antimeridian crossing, mobile navigation, and captures screenshots.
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

// Ensure screenshots directory exists
fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

// Simple static server for web/out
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
    '.txt': 'text/plain',
  };

  return http.createServer((req, res) => {
    let reqPath = decodeURI(req.url.split('?')[0]);
    if (reqPath.endsWith('/')) {
      reqPath += 'index.html';
    }

    let filePath = path.join(OUT_DIR, reqPath);

    // If file doesn't exist, try adding /index.html
    if (!fs.existsSync(filePath) && fs.existsSync(path.join(filePath, 'index.html'))) {
      filePath = path.join(filePath, 'index.html');
    }

    if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      const ext = path.extname(filePath).toLowerCase();
      const contentType = MIME_TYPES[ext] || 'application/octet-stream';
      res.writeHead(200, {
        'Content-Type': contentType,
        'Access-Control-Allow-Origin': '*',
      });
      fs.createReadStream(filePath).pipe(res);
    } else {
      // 404 fallback
      const notFoundPath = path.join(OUT_DIR, '404.html');
      if (fs.existsSync(notFoundPath)) {
        res.writeHead(404, { 'Content-Type': 'text/html' });
        fs.createReadStream(notFoundPath).pipe(res);
      } else {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('404 Not Found');
      }
    }
  });
}

async function runTests() {
  const server = createStaticServer();
  await new Promise((resolve) => server.listen(PORT, resolve));
  console.log(`[SERVER] Serving ${OUT_DIR} at ${BASE_URL}`);

  let browser;
  try {
    // Try launching with channel 'msedge' or default chromium
    try {
      browser = await chromium.launch({ channel: 'msedge', headless: true });
      console.log('[BROWSER] Launched Microsoft Edge browser.');
    } catch {
      browser = await chromium.launch({ headless: true });
      console.log('[BROWSER] Launched default Chromium browser.');
    }
  } catch (err) {
    console.error('[BROWSER ERROR] Failed to launch browser:', err);
    server.close();
    process.exit(1);
  }

  const testReport = {
    timestamp: new Date().toISOString(),
    routes_tested: [],
    screenshots_captured: [],
    assertions_passed: 0,
    assertions_failed: 0,
    failures: [],
  };

  function assert(condition, message) {
    if (condition) {
      testReport.assertions_passed++;
      console.log(`  ✓ [PASS] ${message}`);
    } else {
      testReport.assertions_failed++;
      testReport.failures.push(message);
      console.error(`  ✗ [FAIL] ${message}`);
    }
  }

  try {
    // =========================================================================
    // 1. DESKTOP TESTS (1440 x 900)
    // =========================================================================
    console.log('\n--- EXECUTING DESKTOP BROWSER TESTS (1440x900) ---');
    const desktopContext = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) TC-GraphFormer-Playwright/1.0',
    });
    const page = await desktopContext.newPage();

    // 1.1 Home Route (/)
    console.log('\nTesting Route: /');
    await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    const homeTitle = await page.title();
    assert(homeTitle.includes('TC-GraphFormer'), 'Home page title contains TC-GraphFormer');
    const heroHeadline = await page.locator('h1').textContent();
    assert(heroHeadline.includes('Multi-Modal Spatiotemporal'), 'Hero headline text matches');
    assert(await page.getByText('109', { exact: true }).first().isVisible(), 'Total storms metric 109 is visible');
    assert(await page.getByText('13,789', { exact: false }).first().isVisible(), 'Observation count metric 13,789 is visible');
    assert(await page.getByText('Non-Operational Scientific Notice', { exact: false }).first().isVisible(), 'Scientific disclaimer visible');

    const homeScreenshot = path.join(SCREENSHOT_DIR, 'desktop_01_home.png');
    await page.screenshot({ path: homeScreenshot, fullPage: true });
    testReport.screenshots_captured.push(homeScreenshot);
    testReport.routes_tested.push('/');

    // 1.2 Storms Route (/storms/)
    console.log('\nTesting Route: /storms/');
    await page.goto(`${BASE_URL}/storms/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1000); // Allow MapLibre canvas init

    // Verify Laura (corrected AL122008 name)
    const lauraVisible = await page.getByText('Laura', { exact: false }).first().isVisible();
    assert(lauraVisible, 'Authoritative corrected storm name "Laura" (AL122008) is visible in list');

    // Test Search Filter: "Genevieve"
    console.log('Testing Storm Search Filter for Genevieve...');
    await page.fill('input[placeholder*="Search storm"]', 'Genevieve');
    await page.waitForTimeout(500);
    assert(await page.getByText('Genevieve', { exact: false }).first().isVisible(), 'Genevieve remains visible after search filter');
    const stormListLaura = page.locator('div.space-y-2 button:has-text("Laura")');
    assert((await stormListLaura.count()) === 0, 'Laura is correctly filtered out of storm list');

    // Select Genevieve (EP072014) to verify antimeridian crossing & trajectory
    await page.click('button:has-text("Genevieve")');
    await page.waitForTimeout(1000);
    const genevieveHeader = await page.locator('h2:has-text("Genevieve")').first().isVisible();
    assert(genevieveHeader, 'Selected storm header displays Genevieve');
    assert(await page.getByText('367 overpasses', { exact: false }).first().isVisible(), 'Genevieve overpass count (367) is visible');

    // Clear search
    await page.fill('input[placeholder*="Search storm"]', '');
    await page.waitForTimeout(500);

    const stormsScreenshot = path.join(SCREENSHOT_DIR, 'desktop_02_storms.png');
    await page.screenshot({ path: stormsScreenshot, fullPage: false });
    testReport.screenshots_captured.push(stormsScreenshot);
    testReport.routes_tested.push('/storms/');

    // 1.3 Forecast Studio Route (/forecast/)
    console.log('\nTesting Route: /forecast/');
    await page.goto(`${BASE_URL}/forecast/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1000);

    // Verify Saved Historical Model Forecast badge
    const modelBadge = await page.getByText('Saved Historical Model Forecast (S24_Ep10)', { exact: false }).first().isVisible();
    assert(modelBadge, 'Badge explicitly states "Saved Historical Model Forecast (S24_Ep10)"');

    // Verify diagnostic cards
    assert(await page.getByText('Vmax Est.', { exact: false }).first().isVisible(), 'Vmax Est card is visible');
    assert(await page.getByText('Pmin Est.', { exact: false }).first().isVisible(), 'Pmin Est card is visible');
    assert(await page.getByText('Rapid Intensification', { exact: false }).first().isVisible(), 'RI diagnostic bar is visible');
    assert(await page.getByText('Uncalibrated model output', { exact: false }).first().isVisible(), 'Uncalibrated RI notice is visible');

    // Capture Predicted state
    const forecastPredScreenshot = path.join(SCREENSHOT_DIR, 'desktop_03_forecast_predicted.png');
    await page.screenshot({ path: forecastPredScreenshot, fullPage: false });
    testReport.screenshots_captured.push(forecastPredScreenshot);

    // Test "Reveal Ground Truth" toggle
    console.log('Testing "Reveal Ground Truth" button...');
    const revealBtn = page.locator('button:has-text("Reveal Ground Truth")').first();
    if (await revealBtn.isVisible()) {
      await revealBtn.click();
      await page.waitForTimeout(800);
      assert(await page.getByText('Ground Truth Revealed', { exact: false }).first().isVisible(), 'State updates to "Ground Truth Revealed"');
      assert(await page.getByText('Hide Ground Truth', { exact: false }).first().isVisible(), 'Button toggles to "Hide Ground Truth"');
    }

    // Step through horizons (+6h, +12h, +24h)
    console.log('Testing Forecast Horizon Stepper buttons...');
    await page.locator('button:has-text("+24h")').first().click();
    await page.waitForTimeout(500);
    assert(await page.getByText('+24h Horizon', { exact: false }).first().isVisible(), 'Horizon stepper displays +24h details');

    const forecastRevealedScreenshot = path.join(SCREENSHOT_DIR, 'desktop_03_forecast_revealed.png');
    await page.screenshot({ path: forecastRevealedScreenshot, fullPage: false });
    testReport.screenshots_captured.push(forecastRevealedScreenshot);
    testReport.routes_tested.push('/forecast/');

    // 1.4 Sensors Route (/sensors/)
    console.log('\nTesting Route: /sensors/');
    await page.goto(`${BASE_URL}/sensors/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Satellite & Environmental Sensor Modalities")').isVisible(), 'Sensors page headline visible');
    assert(await page.locator('text=Strict Physical Realism').isVisible(), 'Sensors physical realism notice visible');

    // Switch to Radar tab
    console.log('Testing sensor tab switch to Radar...');
    await page.click('button:has-text("RADAR")');
    await page.waitForTimeout(500);
    assert(await page.locator('h2:has-text("Spaceborne Precipitation Radar (Ku)")').isVisible(), 'Radar specifications visible');

    const sensorsScreenshot = path.join(SCREENSHOT_DIR, 'desktop_04_sensors.png');
    await page.screenshot({ path: sensorsScreenshot, fullPage: false });
    testReport.screenshots_captured.push(sensorsScreenshot);
    testReport.routes_tested.push('/sensors/');

    // 1.5 Architecture Route (/architecture/)
    console.log('\nTesting Route: /architecture/');
    await page.goto(`${BASE_URL}/architecture/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Two-Tower Spatiotemporal Architecture")').isVisible(), 'Architecture headline visible');
    assert(await page.locator('a:has-text("Download Publication PDF")').isVisible(), 'Download Publication PDF button visible');

    // Step to Stage 04: Spatial Graph
    await page.click('button:has-text("STAGE 04")');
    await page.waitForTimeout(500);
    assert(await page.locator('h3:has-text("Polar Spatial Graph Network")').isVisible(), 'Stage 04 details displayed');

    const archScreenshot = path.join(SCREENSHOT_DIR, 'desktop_05_architecture.png');
    await page.screenshot({ path: archScreenshot, fullPage: false });
    testReport.screenshots_captured.push(archScreenshot);
    testReport.routes_tested.push('/architecture/');

    // 1.6 Research Route (/research/)
    console.log('\nTesting Route: /research/');
    await page.goto(`${BASE_URL}/research/`, { waitUntil: 'networkidle' });
    assert(await page.locator('h1:has-text("Research Benchmarks & Scientific Claims Audit")').isVisible(), 'Research page headline visible');
    assert(await page.locator('text=One-Time Held-Out Evaluation Protocol').isVisible(), 'Formal evaluation notice visible');

    // Toggle to Validation Split
    await page.click('button:has-text("Validation Split")');
    await page.waitForTimeout(500);
    assert(await page.locator('text=Task A: Intensity/Pressure Estimation').first().isVisible(), 'Task A benchmark rows displayed');

    const researchScreenshot = path.join(SCREENSHOT_DIR, 'desktop_06_research.png');
    await page.screenshot({ path: researchScreenshot, fullPage: false });
    testReport.screenshots_captured.push(researchScreenshot);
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

    // 2.1 Mobile Home
    await mobilePage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    assert(await mobilePage.locator('h1').isVisible(), 'Mobile hero headline visible');

    // Test Mobile Menu drawer
    console.log('Testing Mobile Navigation drawer toggle...');
    const menuBtn = mobilePage.locator('button[aria-label="Toggle menu"]');
    if (await menuBtn.isVisible()) {
      await menuBtn.click();
      await mobilePage.waitForTimeout(500);
      assert(await mobilePage.locator('nav a:has-text("Storm Explorer")').isVisible(), 'Mobile menu drawer opened');
    }

    const mobileHomeScreenshot = path.join(SCREENSHOT_DIR, 'mobile_01_home.png');
    await mobilePage.screenshot({ path: mobileHomeScreenshot, fullPage: false });
    testReport.screenshots_captured.push(mobileHomeScreenshot);

    // 2.2 Mobile Forecast Studio
    await mobilePage.goto(`${BASE_URL}/forecast/`, { waitUntil: 'networkidle' });
    await mobilePage.waitForTimeout(1000);
    assert(await mobilePage.locator('text=Vmax Est.').isVisible(), 'Mobile forecast diagnostic card visible');

    const mobileForecastScreenshot = path.join(SCREENSHOT_DIR, 'mobile_02_forecast.png');
    await mobilePage.screenshot({ path: mobileForecastScreenshot, fullPage: false });
    testReport.screenshots_captured.push(mobileForecastScreenshot);

    await mobileContext.close();

  } catch (testErr) {
    console.error('[TEST SUITE ERROR]', testErr);
    testReport.failures.push(String(testErr));
    testReport.assertions_failed++;
  } finally {
    await browser.close();
    server.close();
    console.log('\n[SERVER] Test server closed.');
  }

  // Write summary report
  const reportPath = path.join(SCREENSHOT_DIR, 'browser_test_report.json');
  fs.writeFileSync(reportPath, JSON.stringify(testReport, null, 2), 'utf-8');
  console.log(`\n============================================================`);
  console.log(`BROWSER AUTOMATION TEST SUMMARY`);
  console.log(`Passed Assertions:  ${testReport.assertions_passed}`);
  console.log(`Failed Assertions:  ${testReport.assertions_failed}`);
  console.log(`Routes Tested:      ${testReport.routes_tested.length}`);
  console.log(`Screenshots Saved:  ${testReport.screenshots_captured.length}`);
  console.log(`Report JSON:        ${reportPath}`);
  console.log(`============================================================\n`);

  if (testReport.assertions_failed > 0) {
    process.exit(1);
  }
}

runTests();
