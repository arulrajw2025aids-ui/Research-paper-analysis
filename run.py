import os
import subprocess
import sys

def main():
    # Detect the path to the virtual environment python interpreter
    if os.name == 'nt':  # Windows
        venv_python = os.path.join(".venv", "Scripts", "python.exe")
    else:
        venv_python = os.path.join(".venv", "bin", "python")
        
    if os.path.exists(venv_python):
        print("=" * 60)
        print("Starting MAS Summarizer Backend Server")
        print("Access the Landing Page: http://127.0.0.1:8001/")
        print("Access the Dashboard:    http://127.0.0.1:8001/dashboard")
        print("Access API Swagger Docs: http://127.0.0.1:8001/docs")
        print("Press Ctrl+C to stop.")
        print("=" * 60)
        
        # Start uvicorn server in reload mode
        cmd = [
            venv_python, 
            "-m", "uvicorn", 
            "main:app", 
            "--host", "127.0.0.1", 
            "--port", "8001", 
            "--reload"
        ]
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            print("\nShutting down backend server.")
    else:
        print("Error: Virtual environment (.venv) was not found.")
        print("Please create one using 'python -m venv .venv' and install requirements.txt.")
        print("Trying to run via standard python system uvicorn...")
        try:
            import uvicorn
            uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
        except ImportError:
            print("Failed: uvicorn is not installed on system python.")

if __name__ == "__main__":
    main()
