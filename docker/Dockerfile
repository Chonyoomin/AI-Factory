FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==8.4.2
COPY run-tests.py /opt/factory/run-tests.py
ENV PYTHONUNBUFFERED=1 HOME=/tmp PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
WORKDIR /project
USER 65534:65534
