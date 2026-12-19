// Exercise the actual, self-contained ML report in an isolated browser.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const viewport = { width: 1440, height: 960, deviceScaleFactor: 1 };
const [action, directory, diagnostics] = process.argv.slice(2);
const toolchain = resolve(process.env.TRADINGDEV_PRESENTATION_TOOLCHAIN || 'tooling/marp');
const require = createRequire(join(toolchain, 'package.json'));

async function main() {
  const puppeteer = require('puppeteer-core');
  const { install, computeExecutablePath } = require('@puppeteer/browsers');
  const lock = JSON.parse(await readFile('tooling/marp/package-lock.json', 'utf8'));
  for (const name of ['puppeteer-core', '@puppeteer/browsers']) {
    const installed = JSON.parse(await readFile(join(toolchain, 'node_modules', name, 'package.json')));
    assert.equal(installed.version, lock.packages['node_modules/' + name].version, name + ' version mismatch');
  }
  const browser = 'chrome-headless-shell';
  const buildId = puppeteer.PUPPETEER_REVISIONS[browser];
  const cacheDir = resolve(process.env.TRADINGDEV_REPORT_BROWSER_CACHE ||
    join(homedir(), '.cache', 'tradingdev', 'report-browser'));
  const options = { browser, buildId, cacheDir };
  if (action === 'setup') await install(options);
  const executablePath = computeExecutablePath(options);
  const actual = execFileSync(executablePath, ['--version'], { encoding: 'utf8', timeout: 10000 }).trim();
  assert.equal(actual.split(' ').at(-1), buildId, 'Chrome Headless Shell version mismatch');
  if (action === 'path') {
    console.log(executablePath);
    return;
  }
  console.log(JSON.stringify({
    case: 'offline-ml-report', viewport, platform: process.platform, arch: process.arch,
    node: process.version, puppeteer: lock.packages['node_modules/puppeteer-core'].version, browser: actual,
  }));
  if (action === 'setup') return;
  assert.equal(action, 'check');
  const downloads = join(directory, 'downloads');
  await mkdir(downloads);
  const instance = await puppeteer.launch({
    executablePath, headless: 'shell', pipe: true,
    userDataDir: join(directory, 'profile'), defaultViewport: viewport,
    args: ['--disable-background-networking', '--host-resolver-rules=MAP * ~NOTFOUND'],
  });
  try {
    await writeFile(join(directory, 'browser.pid'), String(instance.process().pid));
    const page = await instance.newPage();
    page.setDefaultTimeout(10000);
    const report = pathToFileURL(join(directory, 'report.html')).href;
    const errors = [];
    page.on('pageerror', error => errors.push('JavaScript: ' + error.message));
    page.on('error', error => errors.push('Page: ' + error.message));
    page.on('requestfailed', request => errors.push('Resource failed: ' + request.url()));
    // CSP can reject a resource before Puppeteer receives a request event.
    await page.evaluateOnNewDocument(() => {
      window.reportResourceFailures = [];
      window.addEventListener('error', event => {
        if (event.target !== window) window.reportResourceFailures.push(
          'Failed resource: ' + event.target.tagName);
      }, true);
      window.addEventListener('securitypolicyviolation', event =>
        window.reportResourceFailures.push('Blocked resource: ' + event.blockedURI));
    });
    await page.setOfflineMode(true);
    await page.setRequestInterception(true);
    page.on('request', request => {
      const url = request.url();
      if (url === report || url.startsWith('data:') || url.startsWith('blob:')) {
        void request.continue();
      } else {
        errors.push('Unexpected resource: ' + url);
        void request.abort();
      }
    });
    await page.goto(report, { waitUntil: 'load' });
    assert.deepEqual([...errors, ...await page.evaluate(() => window.reportResourceFailures)], []);
    if (diagnostics) await page.screenshot({ path: join(diagnostics, 'initial.png') });

    for (const [index, label, id, source] of [
      [0, '模型甲', 'model-a', '後端模型產生 (backend_model)'],
      [1, '陣列乙', 'array-b', '呼叫端自備陣列 (caller_array)'],
    ]) {
      const target = '#ml-candidate-' + index;
      const selector = '#ml a[href="' + target + '"]';
      const link = await page.$eval(selector, a => [a.innerText, a.closest('th').innerText]);
      assert.equal(link[0], label);
      assert.ok(link[1].includes(source) && link[1].includes(id), 'ranking source mismatch');
      await page.click(selector);
      await page.waitForFunction(hash => location.hash === hash, {}, target);
      assert.ok(await page.$eval(target, el => el.getBoundingClientRect().top < innerHeight));
      await page.click(target + ' > summary');
      await page.waitForSelector(target + '[open] table', { visible: true });
      const rows = await page.$$eval(target + ' tr', elements => Object.fromEntries(
        elements.map(row => [...row.cells].map(cell => cell.innerText))));
      assert.equal(rows['訊號來源'], source);
      assert.equal(rows['評估視窗（window）'], '20');
      assert.equal(rows['候選編號'], '9007199254740993');
    }
    await page.click('[data-ml-hidden-metrics] > summary');
    await page.waitForSelector('[data-ml-hidden-metrics][open] table', { visible: true });
    const metrics = await page.$$eval('[data-ml-hidden-metrics] tbody tr', rows =>
      rows.map(row => [...row.querySelectorAll('[data-ml-state]')].map(
        cell => [cell.dataset.mlState, cell.innerText])));
    assert.equal(metrics.length, 2);
    assert.deepEqual(metrics[0], [['value', '0.0']]);
    assert.deepEqual(metrics[1], [['absent', '未記錄（absent）']]);
    const ranked = await page.$$eval('#ml > .scroll:first-of-type tbody tr', rows =>
      rows.map(row => row.querySelector('[data-ml-state]').innerText));
    assert.deepEqual(ranked, ['0.1234567890123456', '不可用（null；含非有限值）']);
    await page.click('.ml-definitions > summary');
    await page.waitForSelector('.ml-definitions[open] table', { visible: true });
    const definitions = await page.$eval('.ml-definitions', el => el.innerText);
    assert.ok(definitions.includes('(ic_mean)') && definitions.includes('單位（原始值）'));
    await page.click('.ml-evidence summary');
    await page.waitForSelector('.ml-evidence details[open] pre', { visible: true });
    const expected = await readFile(join(directory, 'expected.json'));
    const visible = await page.$eval('.ml-evidence pre', el => el.innerText);
    assert.equal(visible, expected.toString('utf8'));
    if (diagnostics) {
      await page.$eval('#ml-candidate-0', el => el.scrollIntoView());
      await page.screenshot({ path: join(diagnostics, 'expanded.png') });
    }

    const session = await instance.target().createCDPSession();
    await session.send('Browser.setDownloadBehavior', {
      behavior: 'allow', downloadPath: downloads, eventsEnabled: true,
    });
    const complete = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Download timed out')), 10000);
      session.on('Browser.downloadProgress', event => {
        if (event.state === 'inProgress') return;
        clearTimeout(timer);
        if (event.state === 'completed') resolve();
        else reject(new Error('Download ' + event.state));
      });
    });
    await Promise.all([complete, page.click('[data-ml-download]')]);
    const received = await readFile(join(downloads, 'ml-evidence.json'));
    assert.ok(received.equals(expected), 'Download bytes differ from saved evidence');
    assert.deepEqual([...errors, ...await page.evaluate(() => window.reportResourceFailures)], []);
    console.log('Verified ML navigation, sources, precision and download bytes.');
  } finally {
    await instance.close();
  }
}

main().catch(error => {
  console.error(error);
  console.error('For missing or mismatched runtimes run scripts/presentations.sh setup and node tooling/report_browser.mjs setup.');
  process.exitCode = 1;
});
