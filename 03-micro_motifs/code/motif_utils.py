"""motif_utils.py -- small helpers shared by the motif scripts (copied from 01-tracenet's tracenet_utils.py)."""

import sys
import json
import pickle as pkl


def save(x, filename):
    with open(filename, 'wb') as file:
        pkl.dump(x, file)


def load(filename):
    with open(filename, 'rb') as file:
        return pkl.load(file)


def override_settings(settings):
    """
    Let command-line options of the form --NAME value replace UPPER_CASE settings,
    e.g. --STEPS 1000 --RAW_TRACKING_FOLDER path/to/tracks. Pass globals(). Does nothing when the
    script is run line by line (no command-line options).
    """
    args = sys.argv[1:]
    if len(args) % 2 != 0:
        raise ValueError('Command-line options must come in pairs: --NAME value')
    for name, value in zip(args[::2], args[1::2]):
        name = name.lstrip('-')
        if name not in settings or not name.isupper():
            raise ValueError(f'Unknown setting {name}')
        old = settings[name]
        if isinstance(old, bool):
            value = value.lower() in ('1', 'true', 'yes')
        elif isinstance(old, int):
            value = int(value)
        elif isinstance(old, float):
            value = float(value)
        settings[name] = value
        print(f'Setting {name} = {value!r}')


def require(settings, names):
    """Stop with a clear message if any of these settings is still empty. Pass globals()."""
    missing = [name for name in names if not settings[name]]
    if missing:
        raise ValueError(f"Not set: {', '.join(missing)}. Give them on the command line (--NAME value) "
                         f"or, when running line by line, fill them in at the top of the script.")


def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)
