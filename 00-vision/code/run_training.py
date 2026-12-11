"""
run_training.py -- start a training script from the command line.

    python run_training.py localizer [--SETTING value ...]
    python run_training.py keypoint  [--SETTING value ...]

e.g. python run_training.py keypoint --LABEL_FOLDER path/to/labels --SAVE_FOLDER path/to/models --EPOCHS 5

Data are loaded by parallel worker processes either way. Why a launcher: Windows starts
each worker as a fresh Python process, which rebuilds itself by re-running the file that was
started from the command line. The training scripts are plain top-level code (so they can be
run chunk by chunk), so a worker re-running one would reach the line that creates the data
loader and stop with an error ("An attempt has been made to start a new process before the
current process has finished its bootstrapping phase"). Started from here, the workers only
re-run this short file, which does nothing for them. (Linux and macOS start workers by copying
the running process, and RStudio launches no file, so neither has this problem.)
"""

import os
import sys
import runpy

if __name__ == '__main__':
    which = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, which, f'{which}_training.py')
    sys.argv = [script] + sys.argv[2:]
    # run_name is not '__main__', so the training script is not treated as the main file
    runpy.run_path(script, run_name='training_script')
