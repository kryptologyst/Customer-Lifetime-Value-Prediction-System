#!/usr/bin/env python3
"""
Quick start script for Customer Lifetime Value prediction system.

This script provides a simple way to get started with the CLV prediction system
by generating synthetic data, training models, and running the demo.
"""

import subprocess
import sys
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(command, description):
    """Run a command and handle errors."""
    logger.info(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"Success: {description}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed: {description}")
        logger.error(f"Error: {e.stderr}")
        return False


def main():
    """Main quick start function."""
    logger.info("Starting CLV Prediction System Quick Start")
    
    # Check if we're in the right directory
    if not Path("pyproject.toml").exists():
        logger.error("Please run this script from the project root directory")
        sys.exit(1)
    
    # Install dependencies
    logger.info("Installing dependencies...")
    if not run_command("pip install -e .", "Installing project dependencies"):
        logger.error("Failed to install dependencies")
        sys.exit(1)
    
    # Create necessary directories
    logger.info("Creating directories...")
    directories = ["logs", "data/raw", "data/processed", "outputs", "assets"]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic data and train models
    logger.info("Training models with synthetic data...")
    if not run_command(
        "python scripts/train.py --generate-data --models linear_regression gradient_boosting xgboost lightgbm",
        "Training CLV models"
    ):
        logger.error("Failed to train models")
        sys.exit(1)
    
    # Run tests
    logger.info("Running tests...")
    if not run_command("pytest tests/ -v", "Running test suite"):
        logger.warning("Some tests failed, but continuing...")
    
    # Start the demo
    logger.info("Starting Streamlit demo...")
    logger.info("The demo will open in your browser at http://localhost:8501")
    logger.info("Press Ctrl+C to stop the demo")
    
    try:
        subprocess.run(["streamlit", "run", "demo/app.py"], check=True)
    except KeyboardInterrupt:
        logger.info("Demo stopped by user")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to start demo: {e}")
        sys.exit(1)
    
    logger.info("Quick start completed successfully!")
    logger.info("You can now:")
    logger.info("1. Explore the interactive demo")
    logger.info("2. Check the outputs/ directory for training results")
    logger.info("3. Modify configs/config.yaml for different settings")
    logger.info("4. Add your own data to the data/raw/ directory")


if __name__ == "__main__":
    main()
