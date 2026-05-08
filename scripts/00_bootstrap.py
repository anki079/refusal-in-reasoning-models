"""Clone andyrdt/refusal_direction into third_party/ for its dataset loaders."""
import subprocess
from refusal_project.config import REFUSAL_DIRECTION_REPO


def main():
    if REFUSAL_DIRECTION_REPO.exists():
        print(f"Already present: {REFUSAL_DIRECTION_REPO}")
        return
    REFUSAL_DIRECTION_REPO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        "git", "clone",
        "https://github.com/andyrdt/refusal_direction",
        str(REFUSAL_DIRECTION_REPO),
    ])
    print(f"Cloned to {REFUSAL_DIRECTION_REPO}")


if __name__ == "__main__":
    main()
