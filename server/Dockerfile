# custmatch-server: the library plus the service, one image for every process
# (API, scheduler, one-off jobs; server/README.md is the operator guide). Build from the repository root:
#   docker build -f server/Dockerfile -t custmatch-server .
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY custmatch ./custmatch
COPY server ./server
RUN pip install --no-cache-dir "pandas>=3" ./ ./server
# unbuffered: the scheduler's and API's logs reach `docker logs` as they happen
ENV CUSTMATCH_DATA_DIR=/data CUSTMATCH_DB_URL=sqlite:////data/custmatch.db PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
ENTRYPOINT ["custmatch-server"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
