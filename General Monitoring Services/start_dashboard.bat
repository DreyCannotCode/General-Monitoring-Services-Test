@echo off
echo Starting dashboard server instantly...
start "" "http://127.0.0.1:8000/Front End/dashboard.html"
python -m http.server 8000 --directory "Front End"
echo Server stopped.
pause

