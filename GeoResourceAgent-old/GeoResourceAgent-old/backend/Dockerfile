FROM python:3.12

WORKDIR /app

RUN pip install poetry poetry-plugin-export

COPY backend/pyproject.toml backend/poetry.lock ./

# Export to requirements.txt so pip resolves correct Linux-platform wheels
# (poetry lock hashes are Mac-specific for native packages like sqlite-vec)
RUN poetry export -f requirements.txt --output requirements.txt --without-hashes && \
    pip install -r requirements.txt

COPY backend/ .
COPY src/ ./src/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
