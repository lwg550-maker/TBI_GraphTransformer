from pathlib import Path
import hashlib
ROOT=Path(__file__).absolute().parent
def checked(file):
    p=Path(file).absolute()
    for component in (*reversed(p.parents),p):
        if component.is_symlink() or component.is_junction():
            raise ValueError("Link rejected")
    if not p.is_file():
        raise FileNotFoundError(p)
    return p

def sha(p):
    with checked(p).open("rb") as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
