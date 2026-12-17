"""Start the MLGuard Gradio Server Mode application locally."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlguard.gradio_server import main

if __name__ == "__main__":
    main()