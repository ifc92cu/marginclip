FROM python:3.12-slim
WORKDIR study
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY code/inkedge code/inkedge
RUN pip install --no-deps .
COPY protocol protocol
COPY dataset_urls.txt .
ENTRYPOINT ["python", "-m", "inkedge"]
