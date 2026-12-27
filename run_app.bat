@echo off
REM HepatoResearch-AI 一键启动
cd /d "%~dp0"
echo [1/2] 检查 Ollama 服务...
curl -s -m 3 http://127.0.0.1:11434/api/tags >nul
if errorlevel 1 (
    echo    未检测到 Ollama，请先启动 Ollama 并执行: ollama pull qwen3.5:4b ^& ollama pull bge-m3
    pause
    exit /b 1
)
echo [2/2] 启动 Web 界面 http://localhost:8501
streamlit run app\main.py --server.port 8501
pause
