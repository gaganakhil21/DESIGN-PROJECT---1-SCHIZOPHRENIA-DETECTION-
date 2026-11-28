import sys
from src.entropy import run

if __name__ == "__main__":
    sizes = [float(a) if "." in a else int(a) for a in sys.argv[1:]] or [None]
    for w in sizes:
        run(w)
