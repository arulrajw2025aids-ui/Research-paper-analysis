import os
from dotenv import load_dotenv

# Load environmental variables
load_dotenv()

# Import the FastAPI application from our refactored routes module
# Uvicorn serves main:app, so importing it here maintains 100% backward-compatibility
from routes import app
