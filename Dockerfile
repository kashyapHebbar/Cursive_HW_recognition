FROM python:3.11-slim
WORKDIR /opt/reader
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/reader/cache
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --create-home reader
COPY pyproject.toml ./
COPY src/ src/
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && python -m pip install --no-cache-dir '.[app]'
USER reader
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["python","-m","uvicorn","cursive_htr.api:app","--host","0.0.0.0","--port","8000"]
