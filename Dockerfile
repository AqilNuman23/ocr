# Use a lightweight official Python image with Debian bookworm
FROM python:3.10-slim-bookworm

# Install basic system dependencies for OpenCV and C++ libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set up the working directory inside the container
WORKDIR /app

# Install python dependencies directly
RUN pip install --no-cache-dir fastapi uvicorn python-multipart easyocr opencv-python-headless numpy scikit-learn joblib pandas

# Expose the API port
EXPOSE 8000

# Copy the app.py file into the container
COPY app.py .
COPY ocr_assessment.py .
COPY region_detector.py .
COPY annotate.py .

# Run the FastAPI server on start
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
