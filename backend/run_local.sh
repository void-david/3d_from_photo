#!/bin/bash
cd "$(dirname "$0")"
exec .venv/bin/uvicorn local_server:web_app --host 127.0.0.1 --port 8000
