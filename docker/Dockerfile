# Image for the Python-only pipeline steps that run on ECS Fargate:
# estimate, forecast and evaluate (generate can run here too).
#
#   docker build -f docker/Dockerfile -t audience-estimation .
#   docker run --rm audience-estimation audience.estimate --scale 0.01
#
# The image holds no credentials: on Fargate the task role provides them.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[reports,aws]" && rm -rf src

# Run as a non-root user.
RUN useradd --create-home --uid 1000 audience
USER audience
WORKDIR /home/audience

ENTRYPOINT ["python", "-m"]
CMD ["audience.estimate"]
