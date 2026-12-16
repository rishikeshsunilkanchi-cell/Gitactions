FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY train_model.py .
RUN python train_model.py

COPY app.py .

EXPOSE 5000

CMD ["python", "app.py"]
