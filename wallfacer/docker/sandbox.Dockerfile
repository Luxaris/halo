# Sandbox for the Gate 0 python tool (wallfacer/gate0.py --python-backend docker), tagged wallfacer-sandbox:1.
# The library versions match the Halo image, so a script behaves here as it will in training.
#   docker build -t wallfacer-sandbox:1 -f wallfacer/docker/sandbox.Dockerfile wallfacer/docker
# gate0 runs it with no network, a read-only root, a 64 MB tmpfs at /work, memory/CPU/pid caps, all capabilities
# dropped and uid 65534.
FROM python:3.12-slim

RUN pip install --no-cache-dir numpy==2.4.6 scipy==1.17.1 sympy==1.14.0 \
    && mkdir -p /work && chown 65534:65534 /work

ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/work TMPDIR=/work \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
USER 65534:65534
CMD ["sleep", "infinity"]
