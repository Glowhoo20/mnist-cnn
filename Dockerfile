FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

# PyTorch CPU sürümünü kur (daha hızlı build ve daha küçük imaj)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision && \
    pip install --no-cache-dir flask gunicorn pillow numpy

COPY --chown=user:user app.py model.py math_model.py requirements.txt ./
COPY --chown=user:user mnist_cnn.pth math_cnn.pth ./
COPY --chown=user:user training_history.json math_history.json mlp_comparison.json eval_cache.json overfit_history.json ./
COPY --chown=user:user templates ./templates
COPY --chown=user:user static ./static

RUN mkdir -p /app/data && chown -R user:user /app

USER user

# MNIST veri setini build sırasında önceden indir (açılışta bekleme olmasın)
RUN python -c "from torchvision import datasets; datasets.MNIST('/app/data', train=True, download=True); datasets.MNIST('/app/data', train=False, download=True)"

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "300", "app:app"]
