# Day 21: the gateway's image (written by Claude at your request).
# Small base: every node pulls this image on every deploy (python:3.11-slim ~130 MB vs python:3.11 ~1 GB).
FROM python:3.11-slim
WORKDIR /app
# Dependencies BEFORE the code: Docker reuses this layer until requirements.txt changes,
# so editing gateway.py rebuilds in ~1 s instead of re-running pip.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway.py .
# Documentation only: publishing the port is compose's job.
EXPOSE 9000
# Exec form: Python is PID 1 and gets docker stop's SIGTERM directly; compose's `command:` supplies the flags.
ENTRYPOINT ["python", "gateway.py"]
