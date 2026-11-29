import os
import sys

from jupyter_book.cli.main import main

from src.common import ROOT, save_environment


# build book và giữ UTF-8 cho đường dẫn tiếng Việt trên Windows
def build_book():
    save_environment()
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    main(["build", str(ROOT / "book"), "--all", "-W"] + sys.argv[1:])


if __name__ == "__main__":
    build_book()
