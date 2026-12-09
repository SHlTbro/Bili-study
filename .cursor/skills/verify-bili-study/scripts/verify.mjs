#!/usr/bin/env node
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "../../../../");
const DEFAULT_REPORT_ROOT = path.join(REPO_ROOT, "test-reports", "verify-bili-study");
const FRONTEND_URL = (process.env.BILI_STUDY_FRONTEND_URL || "http://127.0.0.1:3322").replace(/\/+$/, "");
const BACKEND_URL = (process.env.BILI_STUDY_BACKEND_URL || "http://127.0.0.1:9988").replace(/\/+$/, "");
const VERIFY_PASSWORD = process.env.VERIFY_PASSWORD || "Test@123456";

const ACCOUNTS = {
  admin: { account: "adm02test", expectedRole: "admin" },
  manager: { account: "mgr01test", expectedRole: "manager" },
  student: { account: "user000001", expectedRole: "student" },
};

const TARGET_COURSES = [
  { seriesId: 3189, cohortId: 8015 },
  { seriesId: 3190, cohortId: 8016 },
  { seriesId: 3191, cohortId: 8017 },
  { seriesId: 3192, cohortId: 8018 },
];

const KNOWN_TRACKED_DEMO_PATH = "/demo/verification.json";
const KNOWN_PILOT_MATERIAL_PATH_RE = /^\/api\/study\/sessions\/\d+\/pilot-material$/;
const REQUIRED_STORES = ["mysql", "milvus", "minio", "neo4j", "redis"];

function parsePort(urlStr, fallback) {
  try {
    const p = new URL(urlStr).port;
    return p ? Number(p) : fallback;
  } catch {
    return fallback;
  }
}

const BACKEND_PORT = parsePort(BACKEND_URL, 9988);
const FRONTEND_PORT = parsePort(FRONTEND_URL, 3322);

function areAllStoresReady(stores) {
  const s = stores || {};
  return REQUIRED_STORES.every((k) => s[k] === true);
}

function buildJourneyResult(journeyId, extraCondition, details, tracker) {
  const passed =
    Boolean(extraCondition) &&
    tracker.unexpectedConsoleErrors.length === 0 &&
    tracker.orbErrors.length === 0;
  return {
    id: journeyId,
    passed,
    details,
    unexpectedConsoleErrors: tracker.unexpectedConsoleErrors,
    orbErrors: tracker.orbErrors,
    knownTrackedIssues: tracker.knownTrackedIssues,
  };
}

function loadPlaywright() {
  const pkgPath = path.join(REPO_ROOT, "bili-study-frontend", "package.json");
  if (!fs.existsSync(pkgPath)) {
    throw new Error(`Missing frontend package.json at ${pkgPath}`);
  }
  const req = createRequire(pkgPath);
  return req("playwright");
}

function resolveBrowserLaunchOptions(pw, headless) {
  const base = { headless };
  if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
    return { mode: "custom-executable", executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH, launchOptions: { ...base, executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH } };
  }
  if (process.env.PLAYWRIGHT_CHANNEL) {
    return { mode: `channel:${process.env.PLAYWRIGHT_CHANNEL}`, executablePath: null, launchOptions: { ...base, channel: process.env.PLAYWRIGHT_CHANNEL } };
  }
  const defaultExe = pw.chromium.executablePath();
  if (defaultExe && fs.existsSync(defaultExe)) {
    return { mode: "playwright-chromium", executablePath: defaultExe, launchOptions: base };
  }
  const standardChannels = [
    {
      channel: "chrome",
      candidates: [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
      ],
    },
    {
      channel: "msedge",
      candidates: [
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
      ],
    },
  ];
  for (const item of standardChannels) {
    const hit = item.candidates.find((p) => fs.existsSync(p));
    if (hit) {
      return { mode: `channel:${item.channel}`, executablePath: hit, launchOptions: { ...base, channel: item.channel } };
    }
  }
  return { mode: "playwright-chromium-missing", executablePath: defaultExe, launchOptions: base };
}

function nowRunId() {
  const d = new Date(Date.now() + 8 * 3600 * 1000);
  const iso = d.toISOString();
  return `${iso.slice(0, 10).replace(/-/g, "")}-${iso.slice(11, 19).replace(/:/g, "")}`;
}

function parseCliArgs(argv) {
  const args = argv.slice(2);
  const subcommand = args[0] && !args[0].startsWith("-") ? args[0] : "help";
  const opts = {
    subcommand,
    runId: "",
    journey: "all",
    reportRoot: DEFAULT_REPORT_ROOT,
    headed: false,
    force: false,
  };
  for (let i = subcommand === "help" && (!args[0] || args[0].startsWith("-")) ? 0 : 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--run-id" && args[i + 1]) {
      opts.runId = args[++i];
    } else if (a === "--journey" && args[i + 1]) {
      opts.journey = args[++i];
    } else if (a === "--report-root" && args[i + 1]) {
      opts.reportRoot = path.resolve(REPO_ROOT, args[++i]);
    } else if (a === "--headed") {
      opts.headed = true;
    } else if (a === "--force") {
      opts.force = true;
    } else if (a === "-h" || a === "--help") {
      opts.subcommand = "help";
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  if (!opts.runId) opts.runId = nowRunId();
  return opts;
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function appendJsonl(filePath, obj) {
  fs.appendFileSync(filePath, `${JSON.stringify(obj)}\n`, "utf-8");
}

function writeJson(filePath, obj) {
  fs.writeFileSync(filePath, `${JSON.stringify(obj, null, 2)}\n`, "utf-8");
}

function readJsonIfExists(filePath) {
  if (!fs.existsSync(filePath)) return null;
  return JSON.parse(fs.readFileSync(filePath, "utf-8"));
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function checkPortOpen(port, host = "127.0.0.1", timeoutMs = 800) {
  return new Promise((resolve) => {
    const socket = new net.Socket();
    let settled = false;
    const done = (ok) => {
      if (!settled) {
        settled = true;
        socket.destroy();
        resolve(ok);
      }
    };
    socket.setTimeout(timeoutMs);
    socket.once("connect", () => done(true));
    socket.once("timeout", () => done(false));
    socket.once("error", () => done(false));
    socket.connect(port, host);
  });
}

async function fetchJson(url, init = {}, timeoutMs = 8000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, { ...init, signal: controller.signal });
    const text = await resp.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      json = null;
    }
    return { status: resp.status, ok: resp.ok, headers: Object.fromEntries(resp.headers.entries()), text, json };
  } finally {
    clearTimeout(timer);
  }
}

function resolveEduPython(env) {
  if (env.EDU_PYTHON && fs.existsSync(env.EDU_PYTHON)) {
    return env.EDU_PYTHON;
  }
  const defaultVenvPy = path.join(REPO_ROOT, "bili-study-agent", ".venv", "Scripts", "python.exe");
  if (fs.existsSync(defaultVenvPy)) {
    return defaultVenvPy;
  }
  return "";
}

function runCmdScript(scriptRelPath, extraEnv = {}) {
  const scriptPath = path.join(REPO_ROOT, scriptRelPath);
  if (!fs.existsSync(scriptPath)) {
    throw new Error(`Missing script: ${scriptPath}`);
  }
  const mergedEnv = { ...process.env, ...extraEnv };
  if (process.platform === "win32") {
    return spawnSync("cmd.exe", ["/c", scriptPath, "--no-pause"], {
      cwd: REPO_ROOT,
      env: mergedEnv,
      encoding: "utf-8",
      stdio: "pipe",
    });
  }
  return spawnSync(scriptPath, ["--no-pause"], {
    cwd: REPO_ROOT,
    env: mergedEnv,
    encoding: "utf-8",
    stdio: "pipe",
  });
}

function getRunPaths(opts) {
  const runDir = path.join(opts.reportRoot, opts.runId);
  const screenshotsDir = path.join(runDir, "screenshots");
  const stateFile = path.join(opts.reportRoot, ".run-state.json");
  return {
    runDir,
    screenshotsDir,
    stateFile,
    doctorFile: path.join(runDir, "doctor.json"),
    summaryFile: path.join(runDir, "summary.json"),
    consoleFile: path.join(runDir, "console.jsonl"),
    networkFile: path.join(runDir, "network.jsonl"),
  };
}

async function cmdLaunch(opts) {
  const paths = getRunPaths(opts);
  ensureDir(paths.runDir);
  ensureDir(paths.screenshotsDir);

  const backendUp = await checkPortOpen(BACKEND_PORT);
  const frontendUp = await checkPortOpen(FRONTEND_PORT);

  if (backendUp && frontendUp) {
    const ready = await fetchJson(`${BACKEND_URL}/health/ready`);
    const fe = await fetchJson(`${FRONTEND_URL}/login-register.html`);
    if (ready.status === 200 && ready.json?.status === "ready" && fe.status === 200) {
      writeJson(paths.stateFile, {
        run_id: opts.runId,
        launched_by_run: false,
        preexisting_ports: { backend: true, frontend: true },
        started_at: new Date().toISOString(),
      });
      console.log(`[launch] Reusing healthy preexisting instance for run ${opts.runId}`);
      return { launched_by_run: false, reused: true, ready: ready.json };
    }
    throw new Error(
      `Ports 9988/3322 are already occupied by an unhealthy instance (ready=${ready.status}, fe=${fe.status}). Run cleanup --force first.`
    );
  }

  if (backendUp !== frontendUp) {
    throw new Error(
      `Partial port occupation detected (backend=${backendUp}, frontend=${frontendUp}). Refusing to double-drive; run cleanup --force first.`
    );
  }

  const pyBin = resolveEduPython(process.env);
  if (!pyBin) {
    throw new Error(
      "Python 3.11 runtime not found at bili-study-agent/.venv/Scripts/python.exe and EDU_PYTHON is unset."
    );
  }

  const proc = runCmdScript(path.join("scripts", "start-v2.cmd"), {
    DEBUG: "false",
    EDU_PYTHON: pyBin,
  });

  if (proc.status !== 0) {
    throw new Error(`start-v2.cmd failed (exit=${proc.status}):\n${proc.stdout}\n${proc.stderr}`);
  }

  writeJson(paths.stateFile, {
    run_id: opts.runId,
    launched_by_run: true,
    preexisting_ports: { backend: false, frontend: false },
    started_at: new Date().toISOString(),
  });

  const deadline = Date.now() + 60_000;
  let lastReady = null;
  let feOk = false;
  while (Date.now() < deadline) {
    try {
      const r = await fetchJson(`${BACKEND_URL}/health/ready`, {}, 5000);
      lastReady = r.json || { status: r.status };
      const f = await fetchJson(`${FRONTEND_URL}/login-register.html`, {}, 5000);
      feOk = f.status === 200;
      if (r.status === 200 && r.json?.status === "ready" && feOk) {
        if (areAllStoresReady(r.json.stores)) {
          console.log(`[launch] Ready in run ${opts.runId}: embedding=${r.json.embedding}, stores=${JSON.stringify(r.json.stores)}`);
          return { launched_by_run: true, reused: false, ready: r.json };
        }
      }
    } catch {
      // retry until deadline
    }
    await sleep(500);
  }
  throw new Error(`Timed out waiting for readiness: feOk=${feOk}, lastReady=${JSON.stringify(lastReady)}`);
}

async function loginApi(account, password) {
  const res = await fetchJson(`${BACKEND_URL}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ account, password }),
  });
  if (res.status !== 200 || !res.json || res.json.code !== 0 || !res.json.data?.access_token) {
    throw new Error(`Login failed for ${account}: status=${res.status} body=${res.text.slice(0, 300)}`);
  }
  const token = res.json.data.access_token;
  const me = await fetchJson(`${BACKEND_URL}/api/auth/me`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (me.status !== 200 || !me.json || me.json.code !== 0) {
    throw new Error(`/api/auth/me failed for ${account}: status=${me.status}`);
  }
  return { token, user: me.json.data };
}

async function cmdDoctor(opts, { skipAuthLogin = false } = {}) {
  const paths = getRunPaths(opts);
  ensureDir(paths.runDir);
  const checks = [];
  const record = (name, ok, detail) => {
    checks.push({ name, ok, detail });
  };

  try {
    const ready = await fetchJson(`${BACKEND_URL}/health/ready`);
    const allStoresOk = areAllStoresReady(ready.json?.stores);
    record("backend_health_ready", ready.status === 200 && ready.json?.status === "ready" && allStoresOk, {
      status: ready.status,
      body: ready.json,
    });
  } catch (e) {
    record("backend_health_ready", false, { error: String(e) });
  }

  try {
    const detail = await fetchJson(`${BACKEND_URL}/health/detail`);
    const milvus = detail.json?.components?.milvus || {};
    record(
      "milvus_loaded_with_rows",
      detail.status === 200 && milvus.loaded === true && Number(milvus.row_count || 0) > 0,
      { status: detail.status, milvus }
    );
  } catch (e) {
    record("milvus_loaded_with_rows", false, { error: String(e) });
  }

  try {
    const fe = await fetchJson(`${FRONTEND_URL}/login-register.html`);
    record("frontend_login_page", fe.status === 200 && fe.text.includes("login-btn"), { status: fe.status });
  } catch (e) {
    record("frontend_login_page", false, { error: String(e) });
  }

  try {
    const series = await fetchJson(`${FRONTEND_URL}/api/series?page=1&page_size=20`);
    const items = series.json?.data?.items || series.json?.items || [];
    const ids = new Set(items.map((x) => Number(x.id)));
    const expectedIds = TARGET_COURSES.map((c) => c.seriesId);
    const hasAll4 = expectedIds.every((id) => ids.has(id));
    record("frontend_proxy_4_courses", series.status === 200 && hasAll4, {
      status: series.status,
      returnedIds: Array.from(ids),
      expectedIds,
    });
  } catch (e) {
    record("frontend_proxy_4_courses", false, { error: String(e) });
  }

  try {
    const unauth = await fetchJson(`${BACKEND_URL}/api/auth/me`);
    record("debug_false_unauth_401", unauth.status === 401, { status: unauth.status });
  } catch (e) {
    record("debug_false_unauth_401", false, { error: String(e) });
  }

  if (!skipAuthLogin) {
    for (const [key, cfg] of Object.entries(ACCOUNTS)) {
      try {
        const { user } = await loginApi(cfg.account, VERIFY_PASSWORD);
        record(`auth_role_${key}`, user.role === cfg.expectedRole, {
          account: cfg.account,
          expectedRole: cfg.expectedRole,
          actualRole: user.role,
        });
      } catch (e) {
        record(`auth_role_${key}`, false, { account: cfg.account, error: String(e) });
      }
    }
  }

  try {
    const pw = loadPlaywright();
    const resolved = resolveBrowserLaunchOptions(pw, true);
    const hasPathOrChannel = Boolean(process.env.PLAYWRIGHT_CHANNEL) || Boolean(resolved.executablePath && fs.existsSync(resolved.executablePath));
    let launchOk = false;
    let browserVersion = "";
    if (hasPathOrChannel) {
      const browser = await pw.chromium.launch(resolved.launchOptions);
      browserVersion = await browser.version();
      await browser.close();
      launchOk = true;
    }
    record("playwright_chromium_binary", hasPathOrChannel && launchOk, {
      mode: resolved.mode,
      executable: resolved.executablePath,
      version: browserVersion,
    });
  } catch (e) {
    record("playwright_chromium_binary", false, { error: String(e) });
  }

  const passed = checks.every((c) => c.ok);
  const report = {
    run_id: opts.runId,
    checked_at: new Date().toISOString(),
    frontend_url: FRONTEND_URL,
    backend_url: BACKEND_URL,
    passed,
    checks,
  };
  writeJson(paths.doctorFile, report);
  console.log(`[doctor] passed=${passed} (${checks.filter((c) => c.ok).length}/${checks.length} checks ok)`);
  if (!passed) {
    const failedNames = checks.filter((c) => !c.ok).map((c) => c.name);
    throw new Error(`Doctor checks failed: ${failedNames.join(", ")}`);
  }
  return report;
}

function attachObservers(page, journeyId, paths, tracker) {
  let pendingKnownDemo404 = 0;
  let lastKnownDemo404Url = "";
  let pendingKnownPilot503 = 0;
  let pendingKnownPilotEapi = 0;
  let lastKnownPilot503Url = "";

  page.on("response", (resp) => {
    const url = resp.url();
    const status = resp.status();
    const req = resp.request();
    const resourceType = req.resourceType();
    const parsedPath = (() => {
      try {
        return new URL(url).pathname;
      } catch {
        return url;
      }
    })();

    const isTrackedDemo = parsedPath === KNOWN_TRACKED_DEMO_PATH && status === 404;
    if (isTrackedDemo) {
      pendingKnownDemo404 += 1;
      lastKnownDemo404Url = url;
    }

    const isTrackedPilot503 = KNOWN_PILOT_MATERIAL_PATH_RE.test(parsedPath) && status === 503;
    if (isTrackedPilot503) {
      pendingKnownPilot503 += 1;
      pendingKnownPilotEapi += 1;
      lastKnownPilot503Url = url;
    }

    const shouldLog =
      resourceType === "media" ||
      parsedPath.startsWith("/api/") ||
      parsedPath.startsWith("/media/") ||
      parsedPath.startsWith("/demo/") ||
      status >= 400;

    if (shouldLog) {
      const entry = {
        ts: new Date().toISOString(),
        journey: journeyId,
        type: "response",
        method: req.method(),
        resourceType,
        url,
        pathname: parsedPath,
        status,
      };
      appendJsonl(paths.networkFile, entry);
      tracker.responses.push(entry);
    }
  });

  page.on("requestfailed", (req) => {
    const url = req.url();
    const failure = req.failure()?.errorText || "unknown";
    const entry = {
      ts: new Date().toISOString(),
      journey: journeyId,
      type: "requestfailed",
      method: req.method(),
      resourceType: req.resourceType(),
      url,
      errorText: failure,
    };
    appendJsonl(paths.networkFile, entry);
    tracker.failedRequests.push(entry);
    if (failure.includes("ERR_BLOCKED_BY_ORB")) {
      tracker.orbErrors.push(entry);
    }
  });

  page.on("pageerror", (err) => {
    const entry = {
      ts: new Date().toISOString(),
      journey: journeyId,
      type: "pageerror",
      message: err?.message || String(err),
      stack: err?.stack || "",
    };
    appendJsonl(paths.consoleFile, entry);
    tracker.unexpectedConsoleErrors.push(entry);
  });

  page.on("console", (msg) => {
    const type = msg.type();
    const text = msg.text();
    const loc = msg.location() || {};
    const locUrl = loc.url || "";
    const entry = {
      ts: new Date().toISOString(),
      journey: journeyId,
      type,
      text,
      location: locUrl,
      pageUrl: page.url(),
    };
    appendJsonl(paths.consoleFile, entry);

    if (text.includes("ERR_BLOCKED_BY_ORB")) {
      tracker.orbErrors.push(entry);
    }

    if (type === "error") {
      const locPath = (() => {
        try {
          return new URL(locUrl).pathname;
        } catch {
          return locUrl;
        }
      })();
      const locMatchesDemo = locUrl.includes(KNOWN_TRACKED_DEMO_PATH);
      const isBrowser404AfterKnownDemo =
        pendingKnownDemo404 > 0 &&
        page.url().includes("/admin-infra.html") &&
        /status of 404/i.test(text);

      const locMatchesPilot = KNOWN_PILOT_MATERIAL_PATH_RE.test(locPath);
      const isBrowser503AfterKnownPilot =
        pendingKnownPilot503 > 0 &&
        page.url().includes("/learning.html") &&
        /status of 503/i.test(text);
      const isEapiAfterKnownPilot =
        pendingKnownPilotEapi > 0 &&
        page.url().includes("/learning.html") &&
        text.includes("[EAPI]") &&
        text.includes("本课文字材料暂不可用");

      if (locMatchesDemo || isBrowser404AfterKnownDemo) {
        if (pendingKnownDemo404 > 0) {
          pendingKnownDemo404 -= 1;
        }
        tracker.knownTrackedIssues.push({
          issue: "#15",
          kind: "missing-demo-verification-json",
          journey: journeyId,
          url: locMatchesDemo ? locUrl : lastKnownDemo404Url,
          pageUrl: page.url(),
          message: text,
        });
      } else if (locMatchesPilot || isBrowser503AfterKnownPilot) {
        if (pendingKnownPilot503 > 0) {
          pendingKnownPilot503 -= 1;
        }
        tracker.knownTrackedIssues.push({
          issue: "#15",
          kind: "missing-pilot-material-pack",
          journey: journeyId,
          url: locMatchesPilot ? locUrl : lastKnownPilot503Url,
          pageUrl: page.url(),
          message: text,
        });
      } else if (isEapiAfterKnownPilot) {
        pendingKnownPilotEapi -= 1;
        tracker.knownTrackedIssues.push({
          issue: "#15",
          kind: "missing-pilot-material-pack-eapi",
          journey: journeyId,
          url: lastKnownPilot503Url,
          pageUrl: page.url(),
          message: text,
        });
      } else {
        tracker.unexpectedConsoleErrors.push(entry);
      }
    }
  });
}

function createTracker() {
  return {
    responses: [],
    failedRequests: [],
    unexpectedConsoleErrors: [],
    orbErrors: [],
    knownTrackedIssues: [],
  };
}

async function loginInBrowser(page, account, password, expectedUrlRegex) {
  await page.waitForSelector("#li-id", { state: "visible" });
  await page.fill("#li-id", account);
  await page.fill("#li-pwd", password);
  await Promise.all([
    page.waitForURL(expectedUrlRegex, { timeout: 20_000 }),
    page.click("#login-btn"),
  ]);
}

async function runJourney1(browser, paths) {
  const journeyId = "J1-auth-guard";
  const tracker = createTracker();
  const details = { unauthRedirects: [], studentDeniedRedirect: null };

  // 1) Unauthenticated access to admin pages must redirect to login-register.html?redirect=... with 0 /api/admin/* calls
  const ctx1 = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page1 = await ctx1.newPage();
    attachObservers(page1, journeyId, paths, tracker);
    for (const target of ["/admin-courses.html", "/admin-infra.html", "/admin-users.html"]) {
      const beforeCount = tracker.responses.length;
      await page1.goto(`${FRONTEND_URL}${target}`, { waitUntil: "domcontentloaded" });
      await page1.waitForURL(/\/login-register\.html\?redirect=/, { timeout: 10_000 });
      const currentUrl = new URL(page1.url());
      const redirectParam = currentUrl.searchParams.get("redirect");
      const adminCalls = tracker.responses
        .slice(beforeCount)
        .filter((r) => r.pathname.startsWith("/api/admin/"));
      if (redirectParam !== target) {
        throw new Error(`Expected redirect=${target}, got ${redirectParam} (url=${page1.url()})`);
      }
      if (adminCalls.length > 0) {
        throw new Error(`Leaked ${adminCalls.length} /api/admin/* calls before auth redirect on ${target}`);
      }
      details.unauthRedirects.push({ target, redirectedTo: page1.url(), adminCalls: adminCalls.length });
    }
    await page1.screenshot({ path: path.join(paths.screenshotsDir, "j1-unauth-redirect.png"), fullPage: true });
  } finally {
    await ctx1.close();
  }

  // 2) Student visiting admin page must see role denial banner and redirect back to dashboard.html
  const ctx2 = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page2 = await ctx2.newPage();
    attachObservers(page2, journeyId, paths, tracker);
    await page2.goto(`${FRONTEND_URL}/login-register.html`, { waitUntil: "domcontentloaded" });
    await loginInBrowser(page2, ACCOUNTS.student.account, VERIFY_PASSWORD, /\/dashboard\.html/);
    await page2.waitForLoadState("networkidle").catch(() => {});

    await page2.goto(`${FRONTEND_URL}/admin-courses.html`, { waitUntil: "domcontentloaded" });
    await page2.waitForFunction(
      () => document.body && document.body.innerText.includes("无管理权限"),
      null,
      { timeout: 10_000 }
    );
    await page2.screenshot({ path: path.join(paths.screenshotsDir, "j1-student-denied-banner.png"), fullPage: true });
    await page2.waitForURL(/\/dashboard\.html/, { timeout: 10_000 });
    details.studentDeniedRedirect = page2.url();
  } finally {
    await ctx2.close();
  }

  return buildJourneyResult(
    journeyId,
    details.unauthRedirects.length === 3 && Boolean(details.studentDeniedRedirect),
    details,
    tracker
  );
}

async function runJourney2(browser, paths) {
  const journeyId = "J2-student-video-playback";
  const tracker = createTracker();
  const details = { coursesVisible: [], brokenImages: 0, videos: [] };

  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page = await ctx.newPage();
    attachObservers(page, journeyId, paths, tracker);

    await page.goto(`${FRONTEND_URL}/login-register.html`, { waitUntil: "domcontentloaded" });
    await loginInBrowser(page, ACCOUNTS.student.account, VERIFY_PASSWORD, /\/dashboard\.html/);
    await page.waitForLoadState("networkidle").catch(() => {});

    await page.goto(`${FRONTEND_URL}/courses.html`, { waitUntil: "domcontentloaded" });
    await page.waitForSelector(".card-link", { timeout: 15_000 });
    await page.waitForLoadState("networkidle").catch(() => {});

    const courseEval = await page.evaluate(() => {
      const links = Array.from(document.querySelectorAll(".card-link")).map((a) => ({
        href: a.getAttribute("href") || "",
        title: (a.getAttribute("aria-label") || a.textContent || "").trim(),
      }));
      const imgs = Array.from(document.querySelectorAll("img"));
      const broken = imgs.filter((img) => !img.complete || img.naturalWidth === 0).length;
      return { links, broken, totalImages: imgs.length };
    });
    details.coursesVisible = courseEval.links;
    details.brokenImages = courseEval.broken;

    for (const c of TARGET_COURSES) {
      if (!courseEval.links.some((l) => l.href.includes(`id=${c.seriesId}`))) {
        throw new Error(`Course ${c.seriesId} missing on /courses.html`);
      }
    }
    if (courseEval.broken > 0) {
      throw new Error(`Found ${courseEval.broken} broken <img> elements on /courses.html`);
    }
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j2-courses.png"), fullPage: true });

    for (const course of TARGET_COURSES) {
      const respStartIdx = tracker.responses.length;
      const targetUrl = `${FRONTEND_URL}/learning.html?series_id=${course.seriesId}&cohort_id=${course.cohortId}`;
      await page.goto(targetUrl, { waitUntil: "domcontentloaded" });

      const videoLocator = page.locator("video.real-video");
      await videoLocator.waitFor({ state: "attached", timeout: 20_000 });
      await videoLocator.scrollIntoViewIfNeeded();

      // Trigger real playback (muted to satisfy browser autoplay policy) so preload="metadata" advances to readyState >= 2
      await videoLocator.evaluate(async (v) => {
        v.muted = true;
        v.preload = "auto";
        if (v.readyState < 2) {
          try {
            await v.play();
          } catch {
            if (v.readyState < 2) {
              v.load();
              try {
                await v.play();
              } catch {
                // waitForFunction below verifies real readyState >= 2
              }
            }
          }
        }
      });

      await page.waitForFunction(
        () => {
          const v = document.querySelector("video.real-video");
          return Boolean(
            v &&
              v.readyState >= 2 &&
              Number.isFinite(v.duration) &&
              v.duration > 0 &&
              v.error === null
          );
        },
        null,
        { timeout: 25_000 }
      );

      const metrics = await videoLocator.evaluate((v) => {
        const rawSrc = v.currentSrc || v.src || "";
        const cleanSrc = (() => {
          try {
            const u = new URL(rawSrc);
            return `${u.origin}${u.pathname}`;
          } catch {
            return rawSrc;
          }
        })();
        return {
          src: cleanSrc,
          readyState: v.readyState,
          networkState: v.networkState,
          duration: Number(v.duration.toFixed(2)),
          currentTime: Number(v.currentTime.toFixed(2)),
          videoWidth: v.videoWidth,
          videoHeight: v.videoHeight,
          paused: v.paused,
          error: v.error ? { code: v.error.code, message: v.error.message } : null,
        };
      });

      const mediaResponses = tracker.responses
        .slice(respStartIdx)
        .filter(
          (r) =>
            r.resourceType === "media" ||
            r.pathname.startsWith("/media/") ||
            r.pathname.includes("/edu-course/")
        );
      const hasValidMediaHttp = mediaResponses.some((r) => r.status === 200 || r.status === 206);
      if (!hasValidMediaHttp) {
        throw new Error(
          `Course ${course.seriesId} video did not observe media HTTP 200/206: ${JSON.stringify(mediaResponses)}`
        );
      }

      await page.screenshot({
        path: path.join(paths.screenshotsDir, `j2-video-${course.seriesId}.png`),
        fullPage: false,
      });

      await videoLocator.evaluate((v) => v.pause()).catch(() => {});

      details.videos.push({
        seriesId: course.seriesId,
        cohortId: course.cohortId,
        ...metrics,
        mediaStatuses: mediaResponses.map((r) => ({ pathname: r.pathname, status: r.status })),
      });
    }
  } finally {
    await ctx.close();
  }

  const allVideosOk =
    details.videos.length === TARGET_COURSES.length &&
    details.videos.every((v) => v.readyState >= 2 && v.duration > 0 && v.error === null);
  return buildJourneyResult(
    journeyId,
    allVideosOk && details.brokenImages === 0,
    details,
    tracker
  );
}

async function runJourney3(browser, paths) {
  const journeyId = "J3-admin-compile-and-infra";
  const tracker = createTracker();
  const details = {
    seriesCount: 0,
    detailApisOk: false,
    compilePanelOpen: false,
    infraViewerChip: "",
    infraDemoRefreshOk: false,
    coreApiStatuses: [],
  };

  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page = await ctx.newPage();
    attachObservers(page, journeyId, paths, tracker);

    await page.goto(`${FRONTEND_URL}/login-register.html`, { waitUntil: "domcontentloaded" });
    await loginInBrowser(page, ACCOUNTS.admin.account, VERIFY_PASSWORD, /\/admin-dashboard\.html/);
    await page.waitForSelector("#view-success:not([hidden])", { timeout: 20_000 });

    // 1) Admin courses list -> click course 3189 -> open lesson compile panel
    const coursesRespStart = tracker.responses.length;
    await page.goto(`${FRONTEND_URL}/admin-courses.html`, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#tbl-body tr.series-row", { timeout: 15_000 });
    details.seriesCount = await page.locator("#tbl-body tr.series-row").count();
    if (details.seriesCount < 4) {
      throw new Error(`Expected >= 4 series rows in admin-courses.html, got ${details.seriesCount}`);
    }
    const seriesListOk = tracker.responses
      .slice(coursesRespStart)
      .some((r) => r.pathname === "/api/admin/courses/series" && r.status === 200);
    if (!seriesListOk) {
      throw new Error("GET /api/admin/courses/series did not return HTTP 200");
    }
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j3-admin-courses.png"), fullPage: true });

    const detailRespStart = tracker.responses.length;
    await page.click('.dd[data-row="3189"] .dd-btn');
    await Promise.all([
      page.waitForURL(/\/admin-course-detail\.html\?id=3189/, { timeout: 15_000 }),
      page.click('.dd[data-row="3189"] a[href="admin-course-detail.html?id=3189"]'),
    ]);

    await page.waitForSelector("[data-vid]", { timeout: 15_000 });
    const requiredDetailPaths = [
      "/api/admin/courses/series/3189",
      "/api/admin/courses/series/3189/cohorts",
    ];
    for (const reqPath of requiredDetailPaths) {
      if (!tracker.responses.slice(detailRespStart).some((r) => r.pathname === reqPath && r.status === 200)) {
        throw new Error(`Missing HTTP 200 for ${reqPath}`);
      }
    }
    const hasModules = tracker.responses
      .slice(detailRespStart)
      .some((r) => /^\/api\/admin\/courses\/cohorts\/\d+\/modules$/.test(r.pathname) && r.status === 200);
    const hasSessions = tracker.responses
      .slice(detailRespStart)
      .some((r) => /^\/api\/admin\/courses\/modules\/\d+\/sessions$/.test(r.pathname) && r.status === 200);
    if (!hasModules || !hasSessions) {
      throw new Error(`Missing HTTP 200 for modules (${hasModules}) or sessions (${hasSessions})`);
    }
    details.detailApisOk = true;

    const compileRespStart = tracker.responses.length;
    await page.locator("[data-vid]").first().click();
    await page.waitForSelector("#video-panel", { state: "visible", timeout: 15_000 });
    await page.waitForSelector("#videoKnowledgeAdmin:not([hidden])", { timeout: 15_000 });
    await page.waitForFunction(
      () => {
        const el = document.getElementById("vkTaskStatus");
        return Boolean(el && el.textContent && el.textContent.trim().length > 0);
      },
      null,
      { timeout: 15_000 }
    );
    const tasksOk = tracker.responses
      .slice(compileRespStart)
      .some((r) => r.pathname === "/api/admin/video-knowledge/tasks" && r.status === 200);
    if (!tasksOk) {
      throw new Error("GET /api/admin/video-knowledge/tasks did not return HTTP 200");
    }
    details.compilePanelOpen = true;
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j3-course-compile.png"), fullPage: true });

    // 2) Admin infra panel
    const infraRespStart = tracker.responses.length;
    await page.goto(`${FRONTEND_URL}/admin-infra.html`, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#view-success:not([hidden])", { timeout: 15_000 });
    await page.waitForFunction(
      () => {
        const chip = document.getElementById("viewer-chip");
        const demo = document.getElementById("demoToolsStatus");
        return Boolean(
          chip &&
            chip.textContent.includes("admin") &&
            demo &&
            !demo.textContent.includes("待验证管理员身份")
        );
      },
      null,
      { timeout: 15_000 }
    );
    details.infraViewerChip = await page.locator("#viewer-chip").innerText();

    const snapshotOk = tracker.responses
      .slice(infraRespStart)
      .some((r) => r.pathname === "/api/admin/infra/snapshot" && r.status === 200);
    const capsOk = tracker.responses
      .slice(infraRespStart)
      .some((r) => r.pathname === "/api/knowledge/admin/document-capabilities" && r.status === 200);
    if (!snapshotOk || !capsOk) {
      throw new Error(`Infra initial APIs failed: snapshot=${snapshotOk}, caps=${capsOk}`);
    }

    const refreshStart = tracker.responses.length;
    await page.click("#runDemo");
    await page.waitForSelector("#view-success:not([hidden])", { timeout: 15_000 });
    const refreshSnapshotOk = tracker.responses
      .slice(refreshStart)
      .some((r) => r.pathname === "/api/admin/infra/snapshot" && r.status === 200);
    if (!refreshSnapshotOk) {
      throw new Error("Clicking #runDemo did not observe HTTP 200 on /api/admin/infra/snapshot");
    }
    details.infraDemoRefreshOk = true;
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j3-admin-infra.png"), fullPage: true });

    details.coreApiStatuses = tracker.responses
      .filter((r) => r.pathname.startsWith("/api/"))
      .map((r) => ({ pathname: r.pathname, status: r.status }));

    const badCoreApis = details.coreApiStatuses.filter((r) => r.status !== 200);
    if (badCoreApis.length > 0) {
      throw new Error(`Unexpected non-200 core API responses: ${JSON.stringify(badCoreApis)}`);
    }
  } finally {
    await ctx.close();
  }

  return buildJourneyResult(
    journeyId,
    details.detailApisOk && details.compilePanelOpen && details.infraDemoRefreshOk,
    details,
    tracker
  );
}

async function runJourney4(browser, paths) {
  const journeyId = "J4-manager-role-boundary";
  const tracker = createTracker();
  const details = {
    grayedNavLinks: [],
    adminUsersBannerText: "",
    browserUsersApiCalls: 0,
    backendDirectUsersStatus: 0,
  };

  let managerToken = "";
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page = await ctx.newPage();
    attachObservers(page, journeyId, paths, tracker);

    await page.goto(
      `${FRONTEND_URL}/login-register.html?redirect=${encodeURIComponent("/admin-courses.html")}`,
      { waitUntil: "domcontentloaded" }
    );
    await loginInBrowser(page, ACCOUNTS.manager.account, VERIFY_PASSWORD, /\/admin-courses\.html/);
    await page.waitForSelector("#tbl-body tr.series-row", { timeout: 15_000 });
    managerToken = await page.evaluate(() => localStorage.getItem("edu:auth:token") || "");

    const navChecks = await page.evaluate(() => {
      return ["admin-users.html", "admin-dashboard.html"].map((href) => {
        const el = document.querySelector(`a[href="${href}"]`);
        if (!el) return { href, found: false };
        return {
          href,
          found: true,
          pointerEvents: el.style.pointerEvents,
          opacity: el.style.opacity,
          title: el.title,
        };
      });
    });
    for (const item of navChecks) {
      if (!item.found || item.pointerEvents !== "none" || parseFloat(item.opacity) > 0.5 || item.title !== "仅 ADMIN 可用") {
        throw new Error(`Expected grayed manager nav for ${item.href}, got ${JSON.stringify(item)}`);
      }
    }
    details.grayedNavLinks = navChecks;
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j4-manager-courses.png"), fullPage: true });

    const usersRespStart = tracker.responses.length;
    await page.goto(`${FRONTEND_URL}/admin-users.html`, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => document.body && document.body.innerText.includes("该模块仅 ADMIN 可用"),
      null,
      { timeout: 15_000 }
    );
    details.adminUsersBannerText = await page.evaluate(() => {
      const el = document.getElementById("u-error");
      return el ? el.innerText.trim() : "";
    });
    const browserUsersCalls = tracker.responses
      .slice(usersRespStart)
      .filter((r) => r.pathname.startsWith("/api/admin/users"));
    details.browserUsersApiCalls = browserUsersCalls.length;
    if (browserUsersCalls.length > 0) {
      throw new Error(`Manager page leaked ${browserUsersCalls.length} /api/admin/users calls`);
    }
    await page.screenshot({ path: path.join(paths.screenshotsDir, "j4-manager-users-guard.png"), fullPage: true });
  } finally {
    await ctx.close();
  }

  // Independent read-only HTTP probe reusing browser manager token (avoids extra /api/auth/login rate-limit hit)
  if (!managerToken) {
    throw new Error("Manager token missing from localStorage after browser login");
  }
  const directUsers = await fetchJson(`${BACKEND_URL}/api/admin/users?page=1&page_size=10`, {
    headers: { Authorization: `Bearer ${managerToken}` },
  });
  details.backendDirectUsersStatus = directUsers.status;
  if (directUsers.status !== 403) {
    throw new Error(`Expected HTTP 403 for manager GET /api/admin/users, got ${directUsers.status}`);
  }

  return buildJourneyResult(
    journeyId,
    details.grayedNavLinks.length === 2 &&
      details.browserUsersApiCalls === 0 &&
      details.backendDirectUsersStatus === 403,
    details,
    tracker
  );
}

function selectJourneys(spec) {
  const all = [
    { key: "j1", id: "J1-auth-guard", fn: runJourney1 },
    { key: "j2", id: "J2-student-video-playback", fn: runJourney2 },
    { key: "j3", id: "J3-admin-compile-and-infra", fn: runJourney3 },
    { key: "j4", id: "J4-manager-role-boundary", fn: runJourney4 },
  ];
  if (!spec || spec === "all") return all;
  const wanted = new Set(spec.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean));
  const selected = all.filter((j) => wanted.has(j.key));
  if (!selected.length) {
    throw new Error(`No matching journeys for --journey ${spec}. Use all, j1, j2, j3, or j4.`);
  }
  return selected;
}

async function cmdDrive(opts) {
  const paths = getRunPaths(opts);
  ensureDir(paths.runDir);
  ensureDir(paths.screenshotsDir);

  const pw = loadPlaywright();
  const resolved = resolveBrowserLaunchOptions(pw, !opts.headed);
  const browser = await pw.chromium.launch(resolved.launchOptions);
  const journeys = selectJourneys(opts.journey);
  const results = [];

  try {
    for (const j of journeys) {
      console.log(`[drive] Running ${j.key}...`);
      try {
        const res = await j.fn(browser, paths);
        results.push(res);
        console.log(
          `[drive] ${res.id}: passed=${res.passed}, unexpectedConsoleErrors=${res.unexpectedConsoleErrors.length}, orbErrors=${res.orbErrors.length}, knownTracked=${res.knownTrackedIssues.length}`
        );
      } catch (err) {
        const message = err?.message || String(err);
        const failRes = {
          id: j.id,
          passed: false,
          error: message,
          details: {},
          unexpectedConsoleErrors: [{ type: "journey_exception", message }],
          orbErrors: [],
          knownTrackedIssues: [],
        };
        results.push(failRes);
        console.log(`[drive] ${j.id}: passed=false, error=${message}`);
      }
    }
  } finally {
    await browser.close();
  }

  const unexpectedTotal = results.reduce((acc, r) => acc + r.unexpectedConsoleErrors.length, 0);
  const orbTotal = results.reduce((acc, r) => acc + r.orbErrors.length, 0);
  const knownTracked = results.flatMap((r) => r.knownTrackedIssues);
  const allPassed = results.every((r) => r.passed) && unexpectedTotal === 0 && orbTotal === 0;

  const summary = {
    run_id: opts.runId,
    finished_at: new Date().toISOString(),
    frontend_url: FRONTEND_URL,
    backend_url: BACKEND_URL,
    debug_mode: false,
    passed: allPassed,
    unexpected_console_errors: unexpectedTotal,
    orb_errors: orbTotal,
    known_tracked_issues: knownTracked,
    journeys: results,
    evidence_dir: path.relative(REPO_ROOT, paths.runDir).replace(/\\/g, "/"),
  };
  writeJson(paths.summaryFile, summary);
  if (!allPassed) {
    throw new Error(`Drive failed: passed=${allPassed}, unexpectedConsoleErrors=${unexpectedTotal}, orbErrors=${orbTotal}`);
  }
  return summary;
}

async function cmdCleanup(opts) {
  const paths = getRunPaths(opts);
  const state = readJsonIfExists(paths.stateFile);
  const shouldStop = opts.force || Boolean(state?.launched_by_run);

  let stopExecuted = false;
  if (shouldStop) {
    const proc = runCmdScript(path.join("scripts", "stop-v2.cmd"));
    if (proc.status !== 0) {
      throw new Error(`stop-v2.cmd failed (exit=${proc.status}):\n${proc.stdout}\n${proc.stderr}`);
    }
    stopExecuted = true;
    const deadline = Date.now() + 15_000;
    while (Date.now() < deadline) {
      const beOpen = await checkPortOpen(BACKEND_PORT);
      const feOpen = await checkPortOpen(FRONTEND_PORT);
      if (!beOpen && !feOpen) break;
      await sleep(300);
    }
  } else {
    console.log("[cleanup] Skipping stop-v2.cmd because instance was preexisting (use --force to override).");
  }

  const beRemaining = await checkPortOpen(BACKEND_PORT);
  const feRemaining = await checkPortOpen(FRONTEND_PORT);
  if (shouldStop && (beRemaining || feRemaining)) {
    throw new Error(`Ports still open after cleanup: ${BACKEND_PORT}=${beRemaining}, ${FRONTEND_PORT}=${feRemaining}`);
  }

  if (fs.existsSync(paths.stateFile)) {
    fs.unlinkSync(paths.stateFile);
  }

  // Verify evidence survival after cleanup
  const summary = readJsonIfExists(paths.summaryFile);
  const screenshots = fs.existsSync(paths.screenshotsDir)
    ? fs.readdirSync(paths.screenshotsDir).filter((f) => f.endsWith(".png"))
    : [];
  const cleanupInfo = {
    cleaned_at: new Date().toISOString(),
    stop_executed: stopExecuted,
    ports_released: { [String(BACKEND_PORT)]: !beRemaining, [String(FRONTEND_PORT)]: !feRemaining },
    evidence_preserved: {
      summary_exists: Boolean(summary),
      screenshot_count: screenshots.length,
      screenshots,
    },
  };
  if (summary) {
    summary.cleanup = cleanupInfo;
    writeJson(paths.summaryFile, summary);
  }
  console.log(
    `[cleanup] stop_executed=${stopExecuted}, ports_released=${JSON.stringify(cleanupInfo.ports_released)}, screenshots=${screenshots.length}`
  );
  return cleanupInfo;
}

async function cmdAll(opts) {
  let driveError = null;
  await cmdLaunch(opts);
  try {
    // In `all` mode, skip redundant doctor login probes because J1-J4 verify all 3 role logins in browser
    // within the /api/auth/login (60s, 10 req) rate-limit budget.
    await cmdDoctor(opts, { skipAuthLogin: opts.journey === "all" });
    await cmdDrive(opts);
  } catch (err) {
    driveError = err;
  } finally {
    await cmdCleanup(opts);
  }
  if (driveError) throw driveError;

  const paths = getRunPaths(opts);
  const summary = readJsonIfExists(paths.summaryFile);
  if (!summary || !summary.passed || !summary.cleanup?.evidence_preserved?.screenshot_count) {
    throw new Error("Final evidence verification failed after cleanup.");
  }
  console.log(`[all] SUCCESS run_id=${opts.runId} | evidence=${summary.evidence_dir}`);
  return summary;
}

function printHelp() {
  console.log(`Usage: node .cursor/skills/verify-bili-study/scripts/verify.mjs <command> [options]

Commands:
  launch    Start backend (:9988, DEBUG=false) and frontend (:3322) and wait for readiness
  doctor    Read-only health, 4-course proxy, DEBUG=false, 3-role auth, and Chromium check
  drive     Run Playwright real-browser journeys (J1-J4)
  cleanup   Stop launched processes (preserves evidence) and verify ports released
  all       Run launch -> doctor -> drive -> cleanup end-to-end

Options:
  --run-id <id>       Run identifier (default: YYYYMMDD-HHMMSS)
  --journey <list>    all | j1 | j2 | j3 | j4 | comma-separated (default: all)
  --report-root <dir> Report root relative to repo root (default: test-reports/verify-bili-study)
  --headed            Launch non-headless Chromium
  --force             Force stop-v2.cmd during cleanup even for preexisting instances
`);
}

async function main() {
  const opts = parseCliArgs(process.argv);
  if (opts.subcommand === "help") {
    printHelp();
    return;
  }
  if (opts.subcommand === "launch") await cmdLaunch(opts);
  else if (opts.subcommand === "doctor") await cmdDoctor(opts);
  else if (opts.subcommand === "drive") await cmdDrive(opts);
  else if (opts.subcommand === "cleanup") await cmdCleanup(opts);
  else if (opts.subcommand === "all") await cmdAll(opts);
  else throw new Error(`Unknown subcommand: ${opts.subcommand}`);
}

main().catch((err) => {
  console.error(`[verify-bili-study] ERROR: ${err?.stack || err}`);
  process.exit(1);
});
