FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-demo-tested.txt .
RUN pip install --no-cache-dir -r requirements-demo-tested.txt && useradd --uid 10001 --create-home mci && mkdir -p /var/data && chown mci:mci /var/data
COPY --chown=mci:mci app ./app
COPY --chown=mci:mci web ./web
COPY --chown=mci:mci preview_assets ./preview_assets
COPY --chown=mci:mci fixtures/online_schema.sql fixtures/synthetic_data.json fixtures/online_manifest.json ./fixtures/
COPY --chown=mci:mci cloud.py deploy_config.py deployment_lock.py datastore.py run.py ./
USER mci
EXPOSE 8000
CMD ["python", "run.py"]
