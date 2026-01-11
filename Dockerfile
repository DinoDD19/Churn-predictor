# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies (if any needed for sklearn/pandas)
# apt-get update && apt-get install -y build-essential ...

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the working directory contents into the container at /app
COPY . .

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Define environment variable
ENV PYTHONUNBUFFERED=1

# Run run_pipeline.py to ensure models are built, then start the server
CMD ["sh", "-c", "python run_pipeline.py && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
