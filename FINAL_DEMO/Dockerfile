ARG BASE_IMAGE=nvcr.io/nvidia/l4t-tensorrt:r10.3.0-runtime
FROM ${BASE_IMAGE}

ARG TRT_DEB_VERSION=10.3.0.30-1+cuda12.5

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    QT_X11_NO_MITSHM=1

ADD --checksum=sha256:576f852981855e5c6cfb9b625ffb51b984ca451f1181b2e70435b005034fad55 \
    https://repo.download.nvidia.com/jetson/jetson-ota-public.asc \
    /etc/apt/trusted.gpg.d/jetson-ota-public.asc

RUN chmod 0644 /etc/apt/trusted.gpg.d/jetson-ota-public.asc \
    && echo "deb https://repo.download.nvidia.com/jetson/common r36.5 main" \
      > /etc/apt/sources.list.d/nvidia-l4t-apt-source.list \
    && echo "deb https://repo.download.nvidia.com/jetson/t234 r36.5 main" \
      >> /etc/apt/sources.list.d/nvidia-l4t-apt-source.list \
    && apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-opencv python3-numpy \
      python3-libnvinfer=${TRT_DEB_VERSION} \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/local/cuda/targets/aarch64-linux/lib/libcudart.so.12 \
      /usr/local/cuda/targets/aarch64-linux/lib/libcudart.so

WORKDIR /app

COPY final_waste_sorter_v16.py web_waste_sorter_v16.py ./
COPY run_v12_final_camera.py run_aihub_waste_tensorrt.py ./
COPY recycle_both_union.py can_vinyl.py ./
COPY final_waste_sorter_v15_config.json class_map_ko.json export_manifest.json ./
COPY engines/ ./engines/
COPY web_v16/ ./web_v16/

RUN mkdir -p /app/logs

EXPOSE 8088
HEALTHCHECK --interval=15s --timeout=3s --start-period=45s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/healthz', timeout=2)" || exit 1

CMD ["python3", "web_waste_sorter_v16.py", "--host", "0.0.0.0", "--port", "8088"]
