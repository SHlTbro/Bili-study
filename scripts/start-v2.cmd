@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "DEBUG=false"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"

set "NO_PAUSE=0"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"

set "REPO_ROOT=%~dp0.."
set "BACKEND_DIR=%REPO_ROOT%\bili-study-agent"
set "FRONTEND_DIR=%REPO_ROOT%\bili-study-frontend"
set "DEFAULT_PY=%BACKEND_DIR%\.venv\Scripts\python.exe"
set "READY_URL=http://127.0.0.1:9988/health/ready"
set "FRONTEND_URL=http://127.0.0.1:3322"

if defined EDU_PYTHON (
  set "PY_BIN=%EDU_PYTHON%"
) else (
  set "PY_BIN=%DEFAULT_PY%"
)

if not exist "%PY_BIN%" (
  echo [FAIL] Python runtime not found: "%PY_BIN%"
  echo Create Python 3.11 + CUDA venv at bili-study-agent\.venv\Scripts\python.exe
  echo or set EDU_PYTHON=^<path-to-python.exe^> before running start-v2.cmd.
  if "%NO_PAUSE%"=="0" pause
  exit /b 2
)

set "PYTHONPATH=%BACKEND_DIR%"

echo [1/3] Checking VM 192.168.85.101 five stores (MySQL/Milvus/MinIO/Neo4j/Redis)...
"%PY_BIN%" -X utf8 -c "import socket,sys; chk=lambda p: (lambda s: (s.settimeout(1.5), s.connect_ex(('192.168.85.101',p)), s.close())[1]==0)(socket.socket()); bad=[n for n,p in [('mysql',3306),('milvus',19530),('minio',9000),('neo4j',7687),('redis',6379)] if not chk(p)]; sys.exit((print('[FAIL] VM stores unreachable:',','.join(bad)) or 1) if bad else print('[OK] All 5 VM stores reachable'))"
if errorlevel 1 (
  if "%NO_PAUSE%"=="0" pause
  exit /b 3
)

echo [2/3] Launching backend :9988 (DEBUG=false) and frontend :3322, then waiting for %READY_URL%...
"%PY_BIN%" -X utf8 -c "import os,shutil,socket,subprocess,sys,time,requests; from pathlib import Path; t0=time.monotonic(); repo=Path(sys.argv[1]).resolve(); py_bin=sys.argv[2]; ready_url=sys.argv[3]; fe_url=sys.argv[4]; backend=repo/'bili-study-agent'; frontend=repo/'bili-study-frontend'; logs=backend/'logs'; logs.mkdir(parents=True,exist_ok=True); fl=getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)|getattr(subprocess,'DETACHED_PROCESS',0)|getattr(subprocess,'CREATE_NO_WINDOW',0); be_env={**os.environ,'DEBUG':'false','PYTHONUTF8':'1','PYTHONPATH':str(backend),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}; fe_env={**os.environ,'DEBUG':'false','PYTHONUTF8':'1','PORT':'3322','HOSTNAME':'127.0.0.1'}; up=lambda p: (lambda s: (s.settimeout(0.5), s.connect_ex(('127.0.0.1',p)), s.close())[1]==0)(socket.socket()); up(9988) or subprocess.Popen([py_bin,'-X','utf8','-m','uvicorn','app.main:app','--host','127.0.0.1','--port','9988'],cwd=str(backend),stdin=subprocess.DEVNULL,stdout=(logs/'v2-backend.log').open('ab'),stderr=subprocess.STDOUT,env=be_env,creationflags=fl); node=shutil.which('node'); (not up(3322) and not node) and sys.exit(4); standalone=frontend/'.next/standalone/server.js'; fe_cmd=[node,str(standalone)] if standalone.is_file() else [node,str(frontend/'node_modules/next/dist/bin/next'),'dev','-p','3322']; up(3322) or subprocess.Popen(fe_cmd,cwd=str(frontend),stdin=subprocess.DEVNULL,stdout=(logs/'v2-frontend.log').open('ab'),stderr=subprocess.STDOUT,env=fe_env,creationflags=fl); s=requests.Session(); s.trust_env=False; last={}; be=False; fe=False; ok=False; [(up(9988) and (be or (lambda r: globals().__setitem__('last', r.json() if 'json' in r.headers.get('content-type','') else {'code':r.status_code}) or (r.status_code==200 and last.get('status')=='ready' and globals().__setitem__('be', True)))(s.get(ready_url,timeout=5))), up(3322) and (fe or (s.get(fe_url,timeout=5).status_code<500 and globals().__setitem__('fe', True))), (be and fe and globals().__setitem__('ok', True)), (ok or time.sleep(0.5))) for _ in range(120) if not ok and (time.monotonic()-t0)<60.0]; print(f'[3/3] READY in {time.monotonic()-t0:.2f}s | /health/ready = {last}' if ok else f'[FAIL] Timeout {time.monotonic()-t0:.2f}s | be={be} fe={fe} last={last}'); sys.exit(0 if ok else 1)" "%REPO_ROOT%" "%PY_BIN%" "%READY_URL%" "%FRONTEND_URL%"
set "RC=%ERRORLEVEL%"
if "%NO_PAUSE%"=="0" pause
exit /b %RC%
