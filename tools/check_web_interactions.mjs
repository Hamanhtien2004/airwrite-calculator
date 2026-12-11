import {chromium} from '@playwright/test';
import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import path from 'node:path';

// Run against a built preview or the deployed Pages URL:
// node tools/check_web_interactions.mjs http://127.0.0.1:4173/
const url = process.argv[2] || 'http://127.0.0.1:4173/';
const outputDirectory = process.argv[3] || 'docs/web';
const report = {url, checks: [], errors: []};
const browsers = [];
async function check(name, action) {
  try {
    const detail = await action();
    report.checks.push({name, passed: true, ...(detail === undefined ? {} : {detail})});
  } catch (error) {
    report.checks.push({name, passed: false, error: error.message});
  }
}
async function darkPixels(page) {
  return page.locator('#traceCanvas').evaluate(canvas => {
    const pixels = canvas.getContext('2d').getImageData(0, 0, 640, 480).data;
    let count = 0;
    for (let i = 0; i < pixels.length; i += 4) if (pixels[i] < 200) count++;
    return count;
  });
}
async function stroke(page, from, to) {
  const box = await page.locator('#traceCanvas').boundingBox();
  const position = ([x, y]) => [box.x + x * box.width, box.y + y * box.height];
  await page.mouse.move(...position(from));
  await page.mouse.down();
  await page.mouse.move(...position(to), {steps: 8});
  await page.mouse.up();
}
async function ready(page) {
  await page.goto(url, {waitUntil: 'networkidle'});
  await page.waitForFunction(() => document.querySelector('#modelStatus').textContent.includes('sẵn sàng'), null, {timeout: 60000});
}

try {
  const browser = await chromium.launch({channel: 'chrome', headless: true, args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream']});
  browsers.push(browser);
  const context = await browser.newContext({viewport: {width: 1440, height: 1050}, permissions: ['camera'], acceptDownloads: true});
  const page = await context.newPage();
  page.on('pageerror', error => report.errors.push(error.message));
  await ready(page);

  await check('Empty board gives a useful recognition message', async () => {
    await page.click('#clear');
    await page.click('#recognize');
    assert.match(await page.locator('#notice').innerText(), /Bảng đang trống/);
    assert.equal(await darkPixels(page), 0);
  });

  await check('Calculator accepts parentheses, decimals, unary minus and operator variants', async () => {
    const cases = [['(2+3)*4', '= 20'], ['-2.5+3.25', '= 0.75'], ['12×8', '= 96'], ['8÷2', '= 4'], ['12:3', '= 4'], ['2x3', '= 6']];
    for (const [expression, expected] of cases) {
      await page.fill('#expression', expression);
      await page.click('#calculate');
      assert.equal(await page.locator('#result').innerText(), expected, expression);
    }
    return {cases: cases.length};
  });

  await check('Calculator rejects executable text and handles empty, malformed and division by zero', async () => {
    await page.evaluate(() => { window.__airwriteInjection = 0; });
    const cases = [['', 'Hãy nhập biểu thức'], ['1/0', 'Không thể chia cho 0'], ['2++', 'Biểu thức không hợp lệ'], ['window.__airwriteInjection=1', 'Biểu thức không hợp lệ'], ['alert(1)', 'Biểu thức không hợp lệ']];
    for (const [expression, expected] of cases) {
      await page.fill('#expression', expression);
      await page.click('#calculate');
      assert.equal(await page.locator('#result').innerText(), expected, expression);
    }
    assert.equal(await page.evaluate(() => window.__airwriteInjection), 0);
    return {cases: cases.length};
  });

  await check('Pointer drawing, button undo, Ctrl+Z and clear restore canvas state', async () => {
    await page.click('#clear');
    await stroke(page, [0.2, 0.3], [0.35, 0.6]);
    const first = await darkPixels(page);
    assert.ok(first > 100);
    await stroke(page, [0.6, 0.3], [0.75, 0.6]);
    const second = await darkPixels(page);
    assert.ok(second > first);
    await page.click('#undo');
    assert.equal(await darkPixels(page), first);
    await page.locator('#traceCanvas').focus();
    await page.keyboard.press('Control+z');
    assert.equal(await darkPixels(page), 0);
    await stroke(page, [0.2, 0.4], [0.8, 0.4]);
    await page.click('#clear');
    assert.equal(await darkPixels(page), 0);
    assert.equal(await page.inputValue('#expression'), '');
  });

  await check('Typing C, P and Space in expression leaves drawing and pen mode intact', async () => {
    await page.selectOption('#exampleSelect', '25+14');
    const before = await darkPixels(page);
    await page.fill('#expression', '');
    await page.locator('#expression').pressSequentially('c p');
    assert.equal(await page.inputValue('#expression'), 'c p');
    assert.equal(await darkPixels(page), before);
    assert.equal(await page.locator('#penStatus').innerText(), 'Chưa cho phép viết');
  });

  await check('Space/P shortcuts pause only while held and manual pause persists', async () => {
    await page.locator('#traceCanvas').focus();
    await page.keyboard.down('Space');
    assert.equal(await page.locator('#penStatus').innerText(), 'Đang nhấc bút');
    await page.keyboard.up('Space');
    assert.equal(await page.locator('#penStatus').innerText(), 'Chưa cho phép viết');
    await page.keyboard.down('p');
    assert.equal(await page.locator('#penStatus').innerText(), 'Đang nhấc bút');
    await page.keyboard.up('p');
    await page.locator('label[for="pause"]').click();
    assert.equal(await page.isChecked('#pause'), true);
    await page.locator('#traceCanvas').focus();
    await page.keyboard.press('p');
    assert.equal(await page.locator('#penStatus').innerText(), 'Đang nhấc bút');
    await page.locator('label[for="pause"]').click();
    assert.equal(await page.isChecked('#pause'), false);
    assert.equal(await page.locator('#penStatus').innerText(), 'Chưa cho phép viết');
  });

  await check('Keyboard activates calculate button with Enter', async () => {
    await page.fill('#expression', '7*(2+3)');
    await page.locator('#calculate').focus();
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('#result').textContent.trim() === '= 35', null, {timeout: 3000});
  });

  await check('Keyboard activates clear button with Space', async () => {
    await page.selectOption('#exampleSelect', '25+14');
    await page.locator('#clear').focus();
    await page.keyboard.press('Space');
    assert.equal(await darkPixels(page), 0);
  });

  await check('Real model produces clickable alternative predictions', async () => {
    await page.selectOption('#exampleSelect', '25+14');
    await page.click('#recognize');
    await page.waitForFunction(() => !document.querySelector('#recognize').disabled);
    assert.equal(await page.inputValue('#expression'), '25+14');
    const predictions = page.locator('#predictions button');
    assert.equal(await predictions.count(), 3);
    const alternative = await predictions.nth(1).locator('span').first().innerText();
    await predictions.nth(1).click();
    assert.equal(await page.inputValue('#expression'), alternative);
    assert.ok((await predictions.nth(1).getAttribute('class')).includes('selected'));
    return {alternative};
  });

  await check('Save produces a PNG download', async () => {
    const downloadPromise = page.waitForEvent('download');
    await page.click('#save');
    const download = await downloadPromise;
    assert.equal(download.suggestedFilename(), 'airwrite-net-viet.png');
    assert.equal(await download.failure(), null);
  });

  await check('Camera starts, processes frames and releases all tracks when stopped', async () => {
    await page.click('#startCamera');
    await page.waitForFunction(() => document.querySelector('#cameraStatus').textContent.includes('kết nối'));
    await page.waitForFunction(() => {
      const timing = document.querySelector('#frameTiming').textContent;
      return /[1-9][0-9]* FPS/.test(timing);
    }, null, {timeout: 15000});
    const timing = await page.locator('#frameTiming').innerText();
    await page.evaluate(() => { window.__airwriteTracks = document.querySelector('#cameraVideo').srcObject.getTracks(); });
    await page.click('#startCamera');
    assert.equal(await page.locator('#cameraStatus').innerText(), 'Camera đang tắt');
    assert.equal(await page.locator('#startCamera').getAttribute('aria-pressed'), 'false');
    assert.equal(await page.evaluate(() => document.querySelector('#cameraVideo').srcObject), null);
    assert.equal(await page.evaluate(() => window.__airwriteTracks.every(track => track.readyState === 'ended')), true);
    return {timing, syntheticCamera: true};
  });

  await check('Model download failure keeps mouse drawing and calculator usable', async () => {
    const failedContext = await browser.newContext();
    await failedContext.route('**/models/air_math_cnn.onnx', route => route.abort('failed'));
    const failed = await failedContext.newPage();
    failed.on('pageerror', error => report.errors.push(error.message));
    try {
      await failed.goto(url, {waitUntil: 'networkidle'});
      await failed.waitForFunction(() => document.querySelector('#modelStatus').textContent.includes('Không tải được'), null, {timeout: 60000});
      assert.equal(await failed.locator('#recognize').isDisabled(), true);
      await failed.fill('#expression', '6*7');
      await failed.click('#calculate');
      assert.equal(await failed.locator('#result').innerText(), '= 42');
      await stroke(failed, [0.2, 0.3], [0.4, 0.6]);
      assert.ok(await darkPixels(failed) > 100);
    } finally { await failedContext.close(); }
  });

  await check('Denied camera permission shows recovery guidance and retains manual input', async () => {
    const deniedBrowser = await chromium.launch({channel: 'chrome', headless: true, args: ['--use-fake-device-for-media-stream']});
    browsers.push(deniedBrowser);
    const deniedContext = await deniedBrowser.newContext();
    const denied = await deniedContext.newPage();
    denied.on('pageerror', error => report.errors.push(error.message));
    const cdp = await deniedContext.newCDPSession(denied);
    await cdp.send('Browser.setPermission', {permission: {name: 'camera'}, setting: 'denied', origin: new URL(url).origin});
    await ready(denied);
    await denied.click('#startCamera');
    await denied.waitForFunction(() => document.querySelector('#cameraStatus').textContent.includes('Không mở được'));
    assert.match(await denied.locator('#notice').innerText(), /chưa cho phép camera/);
    assert.equal(await denied.locator('#startCamera').isDisabled(), false);
    await denied.fill('#expression', '2+2');
    await denied.click('#calculate');
    assert.equal(await denied.locator('#result').innerText(), '= 4');
    await stroke(denied, [0.2, 0.3], [0.4, 0.6]);
    assert.ok(await darkPixels(denied) > 100);
  });
} catch (error) {
  report.errors.push(error.stack || error.message);
} finally {
  await Promise.allSettled(browsers.map(browser => browser.close()));
}

report.passed = report.checks.filter(check => check.passed).length;
report.failed = report.checks.filter(check => !check.passed).length;
await mkdir(outputDirectory, {recursive: true});
await writeFile(path.join(outputDirectory, 'interaction-check.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
if (report.failed || report.errors.length) process.exitCode = 1;
