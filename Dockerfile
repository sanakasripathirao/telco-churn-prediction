FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY output/metrics.json output/feature_importance.csv ./
COPY app.py ./
COPY static ./static

# Train the serving artifact inside the image so the pickled pipeline always
# matches the scikit-learn version installed here (and not the dev machine).
RUN python src/churn_model.py

RUN useradd --create-home --uid 10001 churn && chown -R churn:churn /app
USER churn

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '8000'))"

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
