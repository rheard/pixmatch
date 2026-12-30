"""
Scripts that mark images, for when there are too many to go through by hand. This is a beta feature: it's only turned on
    for users that have a SCRIPTS_FOLDER when the app starts, and it isn't in the README yet.

A script is a Python file in that folder, which runs when it's chosen under Auto-select. These names are defined for it:
    groups: The groups of duplicates that were found, each one a list of its images (see ScriptImage).
    DELETE, IGNORE, KEEP: What an image can be marked as, with its `mark` method.

Scripts only mark images, like clicking on them does. Nothing is deleted until the user presses Delete.
"""
import io
import traceback

from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Iterable, Mapping

from pixmatch import ImageInfo, ZipPath
from pixmatch.gui.widgets import SelectionValue, SelectionValues

SCRIPTS_FOLDER = Path.home() / ".pixmatch" / "scripts"


class ScriptImage:
    """
    An image in a group of duplicates, as a script sees it.

    Attributes:
        path (Path): Where the image is. If it's in a zip, that's as if the zip were a folder.
        name (str): Its file name.
        folder (Path): The folder it's in.
        in_zip (bool): Is it in a zip? Zips are read-only, so marking it for delete does nothing.
        width (int): In pixels, as it's displayed. 0 with Hash match, which doesn't open files as images.
        height (int): Like width.
        pixels (int): width * height
        file_size (int): In bytes.
        modified (datetime): When its file (or the zip it's in) was last changed.
    """

    def __init__(self, path: ZipPath, info: ImageInfo, states: Mapping[ZipPath, SelectionValue],
                 marks: dict[ZipPath, SelectionValue]):
        self._zip_path = path
        self._states = states
        self._marks = marks

        self.path = Path(str(path))
        self.name = self.path.name
        self.folder = self.path.parent
        self.in_zip = path.is_zip
        self.width, self.height, self.file_size, modified = info
        self.pixels = self.width * self.height
        # In local time without a timezone, so that it can be compared to a plain datetime(2024, 1, 31)
        self.modified = datetime.fromtimestamp(modified)  # ruff: ignore[call-datetime-fromtimestamp]

    def __repr__(self) -> str:
        return f"<{self.name}, {self.width}x{self.height}>"

    @property
    def marked(self) -> SelectionValue:
        """What the image is marked as now, by this script or before it"""
        return self._marks.get(self._zip_path) or self._states.get(self._zip_path, SelectionValues.KEEP)

    def mark(self, state: SelectionValue):
        """Mark the image as DELETE, IGNORE or KEEP"""
        if state not in (SelectionValues.DELETE, SelectionValues.IGNORE, SelectionValues.KEEP):
            raise ValueError(f"An image can be marked as DELETE, IGNORE or KEEP, but not as {state!r}")

        if not (self.in_zip and state == SelectionValues.DELETE):
            self._marks[self._zip_path] = state


@dataclass
class ScriptResult:
    """What a script did"""
    marks: dict[ZipPath, SelectionValue] = field(default_factory=dict)  # The images it marked. Empty if it had an error
    groups_marked: int = 0  # How many groups those are in
    groups_spared: int = 0  # How many groups it marked every image of for delete. Those marks are left out
    output: str = ''  # What it printed
    error: str = ''  # What went wrong, if something did


def run_script(
        file: Path,
        groups: Iterable[Iterable[ZipPath]],
        infos: Mapping[ZipPath, ImageInfo],
        states: Mapping[ZipPath, SelectionValue],
) -> ScriptResult:
    """
    Run a script on groups of duplicates, to find out what it marks. Marking it is up to the caller.

    A script never gets to mark every image in a group for delete, counting the ones that were marked before it ran.

    Args:
        file (Path): The script.
        groups (Iterable[Iterable[ZipPath]]): The groups of duplicates.
        infos (Mapping[ZipPath, ImageInfo]): The details of every image in the groups.
        states (Mapping[ZipPath, SelectionValue]): What images are marked as already.

    Returns:
        ScriptResult: What it did.
    """
    marks = {}
    output = io.StringIO()
    # The script gets lists of its own, so whatever it does to them doesn't change which images are checked below
    groups = [list(group) for group in groups]
    names = {
        "groups": [[ScriptImage(path, infos[path], states, marks) for path in group] for group in groups],
        "DELETE": SelectionValues.DELETE,
        "IGNORE": SelectionValues.IGNORE,
        "KEEP": SelectionValues.KEEP,
        "print": partial(print, file=output),
    }
    try:
        exec(compile(file.read_bytes(), str(file), "exec"), names)  # ruff: ignore[exec-builtin]
    except (Exception, SystemExit) as e:  # ruff: ignore[blind-except]
        # The last line of the script itself: the error can be raised by something that it called
        lines = [line for frame, line in traceback.walk_tb(e.__traceback__) if frame.f_code.co_filename == str(file)]
        line = lines[-1] if lines else getattr(e, "lineno", None)  # If it can't be compiled, only the error knows
        message = traceback.format_exception_only(e)[-1].strip()
        return ScriptResult(output=output.getvalue(), error=f"Line {line}: {message}" if line else message)

    result = ScriptResult(marks, output=output.getvalue())
    for group in groups:
        marked = [path for path in group if path in marks]
        if marked and all((marks.get(path) or states.get(path)) == SelectionValues.DELETE for path in group):
            result.groups_spared += 1
            for path in marked:
                del marks[path]
        elif marked:
            result.groups_marked += 1

    return result
