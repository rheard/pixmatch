# TODO: Validate that users don't select overlapping paths...


import logging
import os
import shutil

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterable, Sequence

from PIL import ImageFile
from PySide6 import QtCore, QtGui, QtWidgets
from send2trash import send2trash

from pixmatch import Finished, ImageMatcher, NewGroup, NewMatch, ZipPath, _is_under, has_image_outside_zips
from pixmatch.gui.scripts import SCRIPTS_FOLDER, run_script
from pixmatch.gui.utils import MAX_SIZE_POLICY, NO_MARGIN
from pixmatch.gui.widgets import (
    STATE_ORDER,
    DirFileSystemModel,
    DuplicateGroupList,
    ImageViewPane,
    SelectionState,
    SelectionValue,
    SelectionValues,
    _prompt_move_clear,
)
from pixmatch.utils import file_id, human_bytes, look_up

# Allow damaged images. This Pillow setting applies to the whole process, so the app sets it rather than pixmatch
#   setting it for anything that imports it. ImageMatcher passes it on to the processes that hash images.
ImageFile.LOAD_TRUNCATED_IMAGES = True

ICON_PATH = Path(__file__).resolve().parent / 'pixmatch.ico'

RECYCLE_BATCH = 100  # The most files that are sent to the recycle bin together, see MainWindow.recycle_files

# The options that hide groups, as they're named in the Options menu, and the group filter each one turns on
#   (see ImageMatcher.set_group_filters)
GROUP_FILTER_OPTIONS = {
    "Hide groups only in zips": has_image_outside_zips,
}

logger = logging.getLogger(__name__)


def ceildiv(a, b):
    """The opposite of floordiv, //"""
    return -(a // -b)


def project_version() -> str:
    """Get the version string to display in the title bar"""
    try:
        return version("pixmatch")
    except PackageNotFoundError:
        return "0.0.0+unknown"


class WorkerSignals(QtCore.QObject):
    """
    Signals from a running worker thread.

    new_group
        Signaled with the NewGroup event when a new match group is found.

    new_match
        Signaled with the NewMatch event when a new match is found.

    finish
        Signaled when execution is finished, and was not killed.
    """

    new_group = QtCore.Signal(object)
    new_match = QtCore.Signal(object)
    finish = QtCore.Signal()


class ProcessorThread(QtCore.QRunnable):
    """Handles executing the processor and transferring data from the processor to the GUI"""

    def __init__(self, processor, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs
        self.processor = processor
        self.signals = WorkerSignals()

        # timer lives on the GUI thread; it polls the library queue
        self._poller = QtCore.QTimer()
        self._poller.setInterval(250)
        self._poller.timeout.connect(self._drain_events)
        self._poller.start()

    def _drain_events(self):
        """Take events from the queue and forward them to the signals"""
        while not self.processor.events.empty():
            evt = self.processor.events.get_nowait()
            if isinstance(evt, NewGroup):
                self.signals.new_group.emit(evt)
            elif isinstance(evt, NewMatch):
                self.signals.new_match.emit(evt)
            elif isinstance(evt, Finished):
                self._poller.stop()
                self.signals.finish.emit()

    def run(self):
        """Execute the processor"""
        self.processor.run(*self.args, **self.kwargs)


class MainWindow(QtWidgets.QMainWindow):
    """
    The main application window emulating VisiPics' primary workflow.

    Key elements:
      - Toolbar with folder selection (stub), Load Test Image, Similarity slider
      - Central area that shows one group/page at a time
      - Prev/Next page navigation
    """

    def __init__(self, start_paths=None):
        super().__init__()
        self.setWindowTitle(f"PixMatch v{project_version()}")
        self.resize(1200, 800)

        # State
        self.deleted_files_count = 0
        self.deleted_files_size = 0
        self.current_page: int = 1
        # The seq of the last event the page already has (see update_group_list). Reset it if the processor is replaced
        self._page_seq = 0
        self.processor = None
        self.file_states = {}
        self._threadpool = QtCore.QThreadPool()

        self.recycle = True
        self.script_menu = None  # See enable_scripts

        # UI build
        self.build_menubar()
        self.build_central()
        self.build_statusbar()
        self.build_extra()
        if SCRIPTS_FOLDER.is_dir():
            self.enable_scripts()

        for start_path in start_paths or []:
            self.selected_file_path_display.addItem(str(start_path))

        if start_paths:
            self.selected_file_path_display.setCurrentRow(0)

        self.setWindowIcon(QtGui.QIcon(QtGui.QPixmap(ICON_PATH)))

    def build_extra(self):
        """Extra items not involved with the main display"""
        self.exit_warning = QtWidgets.QMessageBox(self)
        self.exit_warning.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        self.exit_warning.setWindowTitle("Close?")
        self.exit_warning.setText("Are you sure you want to quit?")
        self.exit_warning.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
        )
        self.exit_warning.setDefaultButton(QtWidgets.QMessageBox.StandardButton.No)
        self.exit_warning.setEscapeButton(QtWidgets.QMessageBox.StandardButton.No)
        self.exit_warning.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)

    def build_menubar(self) -> None:
        """Creates the top menu bar"""
        menu = self.menuBar()

        # region File menu
        load_project = QtGui.QAction("Load Project...", self, enabled=False)
        save_project = QtGui.QAction("Save Project...", self, enabled=False)
        exit_project = QtGui.QAction("Exit", self)
        exit_project.triggered.connect(lambda *_: self.close())

        file_menu = menu.addMenu("&File")
        file_menu.addAction(load_project)
        file_menu.addAction(save_project)
        file_menu.addSeparator()
        file_menu.addAction(exit_project)
        # endregion

        # region Edit menu
        # TODO: When adding this, make sure not to allow marking a zip file as delete
        self.mark_delete_menu = QtGui.QAction("Delete", self)
        self.mark_delete_group_menu = QtGui.QAction("Delete Group", self)
        self.mark_delete_folder_menu = QtGui.QAction("Delete Folder", self)
        mark_ignore = QtGui.QAction("Ignore", self)
        mark_ignore_group = QtGui.QAction("Ignore Group", self)
        mark_ignore_folder = QtGui.QAction("Ignore Folder", self)
        self.mark_ignore_zip_menu = QtGui.QAction("Ignore Zip", self)
        self.mark_move_menu = QtGui.QAction("Move this file...", self)
        mark_symlink = QtGui.QAction("Symlink this file...", self, enabled=False)
        unmark = QtGui.QAction("Un-select", self)
        unmark_group = QtGui.QAction("Un-select Group", self)
        unmark_folder = QtGui.QAction("Un-select Folder", self)
        self.unmark_zip_menu = QtGui.QAction("Un-select Zip", self)

        self.mark_delete_menu.triggered.connect(self.mark_delete)
        self.mark_delete_group_menu.triggered.connect(self.mark_delete_group)
        self.mark_delete_folder_menu.triggered.connect(self.mark_delete_folder)
        self.mark_move_menu.triggered.connect(self.mark_move)
        mark_ignore.triggered.connect(self.mark_ignore)
        mark_ignore_group.triggered.connect(self.mark_ignore_group)
        mark_ignore_folder.triggered.connect(self.mark_ignore_folder)
        self.mark_ignore_zip_menu.triggered.connect(self.mark_ignore_zip)
        unmark.triggered.connect(self.mark_unmark)
        unmark_group.triggered.connect(self.mark_unmark_group)
        unmark_folder.triggered.connect(self.mark_unmark_folder)
        self.unmark_zip_menu.triggered.connect(self.mark_unmark_zip)

        edit_menu = menu.addMenu("&Edit")
        edit_menu.addAction(self.mark_delete_menu)
        edit_menu.addAction(self.mark_delete_group_menu)
        edit_menu.addAction(self.mark_delete_folder_menu)
        edit_menu.addSeparator()
        edit_menu.addAction(mark_ignore)
        edit_menu.addAction(mark_ignore_group)
        edit_menu.addAction(mark_ignore_folder)
        edit_menu.addAction(self.mark_ignore_zip_menu)
        edit_menu.addSeparator()
        edit_menu.addAction(self.mark_move_menu)
        edit_menu.addAction(mark_symlink)
        edit_menu.addSeparator()
        edit_menu.addAction(unmark)
        edit_menu.addAction(unmark_group)
        edit_menu.addAction(unmark_folder)
        edit_menu.addAction(self.unmark_zip_menu)
        # endregion

        # region View menu
        page_next = QtGui.QAction("Next page", self)
        page_next.triggered.connect(self.on_page_up)
        page_back = QtGui.QAction("Previous page", self)
        page_back.triggered.connect(self.on_page_down)
        self.preview_resized = QtGui.QAction("Preview resized", self, checked=True, checkable=True)
        preview_full_size = QtGui.QAction("Preview full size", self, checkable=True)

        preview_options_grp = QtGui.QActionGroup(self)
        preview_options_grp.setExclusive(True)
        preview_options_grp.addAction(preview_full_size)
        preview_options_grp.addAction(self.preview_resized)

        # TODO: I'm not sure why we would want to slow display?
        #   and show differences has never worked for me
        # QtGui.QAction("Slow preview display", self)
        # QtGui.QAction("Show differences", self)

        view_menu = menu.addMenu("&View")
        view_menu.addAction(page_next)
        view_menu.addAction(page_back)
        view_menu.addSeparator()
        view_menu.addAction(self.preview_resized)
        view_menu.addAction(preview_full_size)
        # endregion

        # region Tools menu
        self.autoselect_action = QtGui.QAction("Auto-select", self)
        self.autoselect_action.setEnabled(False)  # TODO: Only for users with scripts for now, see enable_scripts

        tool_menu = menu.addMenu("&Tools")
        tool_menu.addAction(self.autoselect_action)
        # endregion

        # region Actions menu
        run_all = QtGui.QAction("Process All Actions", self)
        run_all.triggered.connect(self.on_all_actions)
        run_move = QtGui.QAction("Move", self)
        run_move.triggered.connect(self.on_move)
        run_delete = QtGui.QAction("Delete", self)
        run_delete.triggered.connect(self.on_delete)
        run_ignore = QtGui.QAction("Save ignored pictures", self)
        run_ignore.triggered.connect(self.on_ignore)

        actions_menu = menu.addMenu("&Actions")
        actions_menu.addAction(run_all)
        actions_menu.addAction(run_move)
        actions_menu.addAction(run_delete)
        actions_menu.addAction(run_ignore)
        # endregion

        # region Options menu
        option_hidden_folders = QtGui.QAction("Show hidden folders", self, checkable=True)
        option_subfolders = QtGui.QAction("Include subfolders", self, checkable=True, checked=True, enabled=False)
        option_rotations = QtGui.QAction("Scan for rotations", self, checkable=True, checked=True, enabled=False)
        option_recycle = QtGui.QAction("Use recycle bin", self, checkable=True, checked=True)

        # TODO: I'm not sure what these two do... I'm willing to add them if someone needs them but I don't.
        # ... = QtGui.QAction("Between folders only", self)
        # ... = QtGui.QAction("Loosen filter automatically", self)

        # Each option that hides groups turns on a group filter, see group_filters
        self._group_filter_options = []  # (option, its group filter)
        for text, group_filter in GROUP_FILTER_OPTIONS.items():
            option = QtGui.QAction(text, self, checkable=True)
            option.triggered.connect(self.change_group_filters)
            self._group_filter_options.append((option, group_filter))

        option_hidden_folders.triggered.connect(self.change_hidden_folders_state)
        option_recycle.triggered.connect(self.change_recycle_state)

        options_menu = menu.addMenu("&Options")
        options_menu.addAction(option_hidden_folders)
        options_menu.addAction(option_subfolders)
        options_menu.addSeparator()
        options_menu.addAction(option_rotations)
        options_menu.addSeparator()
        for option, _ in self._group_filter_options:
            options_menu.addAction(option)
        options_menu.addSeparator()
        options_menu.addAction(option_recycle)
        # endregion

    def build_central(self) -> None:
        """Creates the central stacked widget area for group pages."""
        style = QtWidgets.QApplication.instance().style()

        # region General controls area (top-right)
        # region Control buttons
        self.autoselect_btn = QtWidgets.QPushButton("Auto-select")
        self.autoselect_btn.setEnabled(False)  # TODO: Like autoselect_action

        tools = QtWidgets.QVBoxLayout()
        tools.addWidget(self.autoselect_btn)

        tool_box = QtWidgets.QGroupBox("Tools")
        tool_box.setLayout(tools)
        tool_box.setMaximumHeight(60)

        process_all_btn = QtWidgets.QPushButton("Process all")
        process_all_btn.clicked.connect(self.on_all_actions)
        move_btn = QtWidgets.QPushButton("Move")
        move_btn.clicked.connect(self.on_move)
        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.clicked.connect(self.on_delete)
        save_ignored_btn = QtWidgets.QPushButton("Save ignored")
        save_ignored_btn.clicked.connect(self.on_ignore)

        actions = QtWidgets.QVBoxLayout()
        actions.addWidget(process_all_btn)
        actions.addWidget(move_btn)
        actions.addWidget(delete_btn)
        actions.addWidget(save_ignored_btn)

        actions_box = QtWidgets.QGroupBox("Actions")
        actions_box.setLayout(actions)
        actions_box.setMaximumHeight(20 + 40 * 3)

        general_controls_btns = QtWidgets.QVBoxLayout()
        general_controls_btns.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        general_controls_btns.setContentsMargins(NO_MARGIN)
        general_controls_btns.addWidget(tool_box)
        general_controls_btns.addWidget(actions_box)
        # endregion

        # region Run Controls
        self.stop_btn = QtWidgets.QPushButton("\u25A0")
        self.stop_btn.setSizePolicy(MAX_SIZE_POLICY)
        self.stop_btn.setCheckable(True)
        self.stop_btn.setChecked(True)
        self.stop_btn.setStyleSheet('QPushButton {font-size: 26pt; color: maroon;}')
        self.stop_btn.clicked.connect(self.on_pause)

        self.start_btn = QtWidgets.QPushButton("\u25B6")
        self.start_btn.setSizePolicy(MAX_SIZE_POLICY)
        self.start_btn.setCheckable(True)
        self.start_btn.setStyleSheet('QPushButton {font-size: 32pt; color: green;}')
        self.start_btn.clicked.connect(self.on_start)

        self.pause_btn = QtWidgets.QPushButton()
        self.pause_btn.setSizePolicy(MAX_SIZE_POLICY)
        self.pause_btn.setCheckable(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.on_pause)
        self.pause_btn.setIcon(style.standardIcon(
            QtWidgets.QStyle.StandardPixmap.SP_MediaPause,
        ))
        self.pause_btn.setIconSize(QtCore.QSize(28, 28))

        run_controls_options_grp = QtWidgets.QButtonGroup(self, exclusive=True)
        run_controls_options_grp.addButton(self.stop_btn)
        run_controls_options_grp.addButton(self.start_btn)
        run_controls_options_grp.addButton(self.pause_btn)

        run_controls = QtWidgets.QHBoxLayout()
        run_controls.setContentsMargins(NO_MARGIN)
        run_controls.addWidget(self.stop_btn)
        run_controls.addWidget(self.start_btn)
        run_controls.addWidget(self.pause_btn)
        # endregion

        labels = QtWidgets.QVBoxLayout()
        labels.setContentsMargins(NO_MARGIN)
        self._remaining_files_label = QtWidgets.QLabel()
        self.set_remaining_files_label(0)
        self._loaded_pictures_label = QtWidgets.QLabel()
        self.set_loaded_pictures_label(0)
        self._dup_pictures_label = QtWidgets.QLabel()
        self.set_duplicate_images_label(0)
        self._dup_groups_label = QtWidgets.QLabel()
        self.set_duplicate_groups_label(0)
        self._deleted_files_count_label = QtWidgets.QLabel()
        self.set_deleted_files_label(0)
        self._deleted_files_size_label = QtWidgets.QLabel()
        self.set_deleted_size_label(0)

        self._timer_label = QtWidgets.QLabel("00:00:00", alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
        self._elapsed_secs = 0
        self._run_timer = QtCore.QTimer(self)
        self._run_timer.setInterval(1000)  # 1s ticks
        self._run_timer.timeout.connect(self._on_run_timer_tick)

        self._label_timer = QtCore.QTimer(self)
        self._label_timer.setInterval(50)
        self._label_timer.timeout.connect(self._on_labels_tick)

        self._progress_bar = QtWidgets.QProgressBar(value=50, textVisible=False)
        labels.addWidget(self._remaining_files_label)
        labels.addWidget(self._loaded_pictures_label)
        labels.addWidget(self._dup_pictures_label)
        labels.addWidget(self._dup_groups_label)
        labels.addWidget(self._deleted_files_count_label)
        labels.addWidget(self._deleted_files_size_label)
        labels.addWidget(self._timer_label)
        labels.addWidget(self._progress_bar)
        labels.addLayout(run_controls)

        # region Settings tabs
        # TODO: Add other setting tabs

        # region Filter tab
        slider_labels = QtWidgets.QVBoxLayout()
        slider_labels.setContentsMargins(NO_MARGIN)
        slider_labels.addWidget(QtWidgets.QLabel(text="Strict", alignment=QtCore.Qt.AlignmentFlag.AlignTop))
        slider_labels.addWidget(QtWidgets.QLabel(text="Basic", alignment=QtCore.Qt.AlignmentFlag.AlignVCenter))
        slider_labels.addWidget(QtWidgets.QLabel(text="Loose", alignment=QtCore.Qt.AlignmentFlag.AlignBottom))

        self.precision_slider = QtWidgets.QSlider(tickPosition=QtWidgets.QSlider.TickPosition.TicksLeft)
        self.precision_slider.setMaximum(10)
        self.precision_slider.setValue(5)
        self.precision_slider.valueChanged.connect(self.on_precision_adjust)

        filter_tab_main = QtWidgets.QHBoxLayout()
        filter_tab_main.setContentsMargins(NO_MARGIN)
        filter_tab_main.addLayout(slider_labels)
        filter_tab_main.addWidget(self.precision_slider)
        filter_tab_main.addWidget(QtWidgets.QLabel(
            text="The slider determines\n"
                 "how strictly the program\n"
                 "checks for similarities\n"
                 "between the images.\n"
                 "Strict means it checks if\n"
                 "an image is the same or\n"
                 "slightly different, loose\n"
                 "allows for a greater\n"
                 "amount of differences.",
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        ))

        filter_tab = QtWidgets.QVBoxLayout()
        self.hash_match_chkbx = QtWidgets.QCheckBox(" Hash match")
        self.hash_match_chkbx.setEnabled(False)
        filter_tab.addWidget(self.hash_match_chkbx)
        filter_tab.addLayout(filter_tab_main)
        # endregion

        # region Settings tab
        cpus = os.cpu_count() or 1
        self._cpu_label = QtWidgets.QLabel()
        self.cpu_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal,
                                            tickPosition=QtWidgets.QSlider.TickPosition.TicksBelow)
        self.cpu_slider.setRange(1, cpus)
        self.cpu_slider.setPageStep(1)
        self.cpu_slider.setTickInterval(1)
        self.cpu_slider.setValue(max(1, cpus))
        self.cpu_slider.valueChanged.connect(self.on_cpu_adjust)
        self.on_cpu_adjust(self.cpu_slider.value())

        settings_tab = QtWidgets.QVBoxLayout()
        settings_tab.addWidget(self._cpu_label)
        settings_tab.addWidget(self.cpu_slider)
        settings_tab.addWidget(QtWidgets.QLabel(
            text="How many of the computer's CPUs a scan uses. Using fewer leaves more of the computer free "
                 "for other things, but the scan takes longer. This can't be changed while a scan is running.",
            wordWrap=True,
        ))
        settings_tab.addStretch(1)
        # endregion

        such = QtWidgets.QTabWidget()
        such.addTab(QtWidgets.QWidget(layout=filter_tab), "Filter")
        such.addTab(QtWidgets.QWidget(layout=settings_tab), "Settings")
        # endregion

        labels_and_such = QtWidgets.QHBoxLayout()
        labels_and_such.setContentsMargins(NO_MARGIN)
        labels_and_such.addWidget(QtWidgets.QWidget(layout=labels, maximumWidth=140))
        labels_and_such.addWidget(such)

        primary_controls = QtWidgets.QVBoxLayout()
        primary_controls.setContentsMargins(NO_MARGIN)
        primary_controls.addLayout(self.build_file_path_selection_display())
        primary_controls.addWidget(QtWidgets.QWidget(layout=labels_and_such, fixedHeight=240))

        general_controls = QtWidgets.QHBoxLayout()
        general_controls.setContentsMargins(NO_MARGIN)
        general_controls.addLayout(primary_controls)
        general_controls.addWidget(QtWidgets.QWidget(layout=general_controls_btns, maximumWidth=130))

        # region File system explorer
        self.file_system_model = DirFileSystemModel()
        self.change_hidden_folders_state(checked=False)
        self.file_system_model.setRootPath("")
        # Every row is the same height, and saying so lets the tree skip measuring each one
        #   (updating one folder's arrow took ~2ms in a folder of 20,000 folders, and 15us like this)
        self.file_system_view = QtWidgets.QTreeView(headerHidden=True, uniformRowHeights=True)
        self.file_system_view.setContentsMargins(NO_MARGIN)
        self.file_system_view.setModel(self.file_system_model)
        self.file_system_view.expanded.connect(self.file_system_model.recheck_children)
        self.file_system_view.setRootIndex(self.file_system_model.index(""))
        self.file_system_view.hideColumn(1)  # Size
        self.file_system_view.hideColumn(2)  # Type
        self.file_system_view.hideColumn(3)  # Date Modified
        file_view_splitter = QtWidgets.QHBoxLayout()
        file_view_splitter.setContentsMargins(NO_MARGIN)
        file_view_splitter.addWidget(self.file_system_view)
        file_view_splitter.addWidget(QtWidgets.QWidget(layout=general_controls, maximumWidth=600))
        # endregion
        # endregion

        outer_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, childrenCollapsible=False)
        inner_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, childrenCollapsible=False)

        inner_splitter.addWidget(QtWidgets.QWidget(layout=file_view_splitter))
        inner_splitter.addWidget(self.build_image_view_area())
        inner_splitter.setSizes([250, 250])

        self.duplicate_group_list = DuplicateGroupList(sizePolicy=MAX_SIZE_POLICY)
        self.duplicate_group_list.groupTileStateChanged.connect(self.on_match_state_changed)
        self.duplicate_group_list.groupTileHovered.connect(self.on_tile_hover)
        self.duplicate_group_list.groupTileMenuAction.connect(self.on_tile_menu_action)
        self.duplicate_group_list.page_down.pressed.connect(self.on_page_down)
        self.duplicate_group_list.page_up.pressed.connect(self.on_page_up)
        self.duplicate_group_list.first_page.pressed.connect(self.on_page_first)
        self.duplicate_group_list.last_page.pressed.connect(self.on_page_last)
        self.duplicate_group_list.pageIndicatorClicked.connect(self.on_page_jump_request)
        outer_splitter.addWidget(self.duplicate_group_list)
        outer_splitter.addWidget(inner_splitter)

        # Create a central widget and layout to hold the splitters
        central_widget = QtWidgets.QWidget()
        hbox = QtWidgets.QHBoxLayout(central_widget)
        hbox.addWidget(outer_splitter)
        self.setCentralWidget(central_widget)

    def _on_run_timer_tick(self):
        """Timer tick for runtime label, increment the elapsed seconds and draw..."""
        if not self.processor:
            return

        # Only count time while actively running
        if not self.processor.is_paused() and not self.processor.is_finished():
            self._elapsed_secs += 1
            h, rem = divmod(self._elapsed_secs, 3600)
            m, s = divmod(rem, 60)
            self._timer_label.setText(f"{h:02d}:{m:02d}:{s:02d}")

    def _on_labels_tick(self):
        """Timer tick for general labels, runs quickly"""
        if not self.processor:
            return

        self.update_labels()

    def on_precision_adjust(self, e):
        """The precision slider has been adjusted, so update the hash checkbox"""
        if e != 10:
            self.hash_match_chkbx.setEnabled(False)
            self.hash_match_chkbx.setChecked(False)
        else:
            self.hash_match_chkbx.setEnabled(True)

    def on_cpu_adjust(self, value: int):
        """The CPU slider has been adjusted, so show its new value"""
        self._cpu_label.setText(f"CPUs to use: {value} of {self.cpu_slider.maximum()}")

    def on_pause(self, e):
        """Pause button has been pressed, so pause"""
        if not e:
            return

        if not self.processor:
            return

        self.processor.pause()
        self._run_timer.stop()
        self._label_timer.stop()

    def on_start(self, e):
        """Start button has been pressed, so start or resume"""
        if not e:
            return

        target_paths = self.file_paths_selected()
        if not target_paths and (not self.processor or self.processor.is_finished()):
            # This click would start a scan, and there's nothing to scan. It checked Start though, so check Stop again
            self.stop_btn.setChecked(True)
            return

        if not self.processor:
            # This is the first time running!
            self.processor = ImageMatcher(
                strength=self.precision_slider.value(),
                exact_match=self.hash_match_chkbx.isChecked(),
                group_filters=self.group_filters(),
                keep_infos=self.script_menu is not None,  # Scripts go by them
            )

        elif self.processor.is_paused() and not self.processor.is_finished():
            # Already started so we just need to resume
            self.processor.resume()
            self.pause_btn.setEnabled(True)
            self._run_timer.start()
            self._label_timer.start()
            return

        elif not self.processor.is_finished():
            # Already running. Start stays checked when it's clicked again, but the click still gets here
            return

        # Each scan makes its own pool of processes when it starts, so this is when a new CPU setting takes effect
        self.processor.processes = self.cpu_slider.value()

        self._thread = ProcessorThread(self.processor, target_paths)
        self._thread.signals.new_group.connect(self.on_new_match_group_found)
        self._thread.signals.new_match.connect(self.on_new_match_found)
        self._thread.signals.finish.connect(self.on_finish)
        self._threadpool.start(self._thread)
        self.pause_btn.setEnabled(True)
        self.precision_slider.setEnabled(False)
        self.hash_match_chkbx.setEnabled(False)
        self.cpu_slider.setEnabled(False)
        self._run_timer.start()
        self._label_timer.start()
        return

    def on_delete(self, *_):
        """Delete button pressed, process delete file states"""
        self.process_file_states({SelectionState.DELETE})

    def on_ignore(self, *_):
        """Ignore button pressed, process ignore file states"""
        self.process_file_states({SelectionState.IGNORE})

    def on_move(self, *_):
        """Move button pressed, process move file states"""
        self.process_file_states({SelectionState.MOVE})

    def on_all_actions(self, *_):
        """All actions button pressed, process all file states"""
        self.process_file_states()

    @property
    def total_pages(self):
        """How many pages are there in the duplicate group list"""
        if not self.processor:
            # Nothing has been scanned yet, so there's only the one empty page
            return 1

        return ceildiv(len(self.processor.matches), self.duplicate_group_list._max_rows) or 1

    def on_finish(self):
        """Finish callback, to update GUI when processing has completed"""
        self.stop_btn.setChecked(True)
        self.pause_btn.setEnabled(False)
        self.cpu_slider.setEnabled(True)
        self._run_timer.stop()
        self._label_timer.stop()
        self._thread = None
        self.update_labels()

    def on_new_match_group_found(self, event: NewGroup):
        """New match group found callback, update the GUI with new match group"""
        page_this_belongs_on, _ = divmod(event.group.match_i, self.duplicate_group_list._max_rows)
        self.duplicate_group_list.update_page_indicator(self.current_page, self.total_pages)

        # If the page was rebuilt after this event was sent, it already has this group
        if event.seq > self._page_seq and self.current_page == page_this_belongs_on + 1:
            self.duplicate_group_list.add_group(event.group.matches)

        self.set_duplicate_groups_label(len(self.processor.matches))

    def on_new_match_found(self, event: NewMatch):
        """New match found callback, update the GUI with new match"""
        page_this_belongs_on, row_this_is = divmod(event.group.match_i, self.duplicate_group_list._max_rows)

        # If the page was rebuilt after this event was sent, it already has this image
        if event.seq > self._page_seq and self.current_page == page_this_belongs_on + 1:
            self.duplicate_group_list._rows[row_this_is].add_tile(event.path)

        self.set_duplicate_images_label(self.processor.duplicate_images)

    def change_hidden_folders_state(self, checked: bool):  # ruff: ignore[boolean-type-hint-positional-argument]
        """Set the file_system_model filter based on if we should show hidden folders"""
        state = (QtCore.QDir.Filter.Dirs
                 | QtCore.QDir.Filter.Drives
                 | QtCore.QDir.Filter.NoDotAndDotDot)

        if checked:
            state |= QtCore.QDir.Filter.Hidden

        self.file_system_model.setFilter(state)

    def change_recycle_state(self, checked: bool):  # ruff: ignore[boolean-type-hint-positional-argument]
        """Change the 'Use recycle bin' state"""
        self.recycle = checked

    def group_filters(self) -> list:
        """The group filters of the options that hide groups (in the Options menu) which are checked"""
        return [group_filter for option, group_filter in self._group_filter_options if option.isChecked()]

    def change_group_filters(self, *_):
        """An option that hides groups was checked or unchecked, so show the groups that the options don't hide"""
        if not self.processor:
            return  # The scan gets them when it starts

        self.processor.set_group_filters(self.group_filters())
        # If there are fewer pages now, stay on the last one
        self.current_page = min(self.current_page, self.total_pages)
        self.update_group_list()
        self.update_labels()

    def set_duplicate_groups_label(self, duplicate_groups: int):
        """Set the duplicate groups count label"""
        self._dup_groups_label.setText(f"Duplicate groups....{duplicate_groups}")

    def set_duplicate_images_label(self, duplicate_images: int):
        """Set the duplicate images count label"""
        self._dup_pictures_label.setText(f"Duplicate pictures..{duplicate_images}")

    def set_remaining_files_label(self, remaining_files: int):
        """Set the remaining files count label"""
        self._remaining_files_label.setText(f"Remaining files....{remaining_files}")

    def set_loaded_pictures_label(self, loaded_pictures: int):
        """Set the loaded pictures count label"""
        self._loaded_pictures_label.setText(f"Loaded pictures..{loaded_pictures}")

    def set_deleted_files_label(self, deleted_files: int):
        """Set the deleted files count label"""
        self._deleted_files_count_label.setText(f"Deleted files...{deleted_files}")

    def set_deleted_size_label(self, deleted_size: int):
        """Set the deleted file size label"""
        self._deleted_files_size_label.setText(f"Deleted size..{human_bytes(deleted_size)}")

    def update_labels(self):
        """Update all of the boring labels that need to be regularly updated, and the progress bar"""
        if not self.processor:
            return

        if self.processor.found_images:
            self._progress_bar.setMaximum(self.processor.found_images)
            self._progress_bar.setValue(self.processor.processed_images)
        else:
            self._progress_bar.setMaximum(100)
            self._progress_bar.setValue(0)

        self.set_remaining_files_label(self.processor.left_to_process)
        self.set_loaded_pictures_label(self.processor.processed_images)
        self.set_duplicate_groups_label(len(self.processor.matches))
        self.set_duplicate_images_label(self.processor.duplicate_images)
        self.set_deleted_files_label(self.deleted_files_count)
        self.set_deleted_size_label(self.deleted_files_size)

    def on_page_jump_request(self):
        """
        Prompt for a page number and jump there.
        Uses a numeric-only dialog with range [1, total_pages].
        """
        total = self.total_pages
        if total == 1:
            return

        val, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Go to page",
            f"Enter a page number (1-{total}):",
            value=self.current_page,
            minValue=1,
            maxValue=total,
        )
        if not ok:
            return

        if val != self.current_page:
            self.current_page = val
            self.update_group_list()

    def on_page_down(self, *_):
        """The page down button has been pressed"""
        if self.total_pages == 1:
            # Theres only one page so do nothing
            return

        # Make the page system rotate around the beginning
        if self.current_page == 1:
            self.current_page = self.total_pages
        else:
            self.current_page -= 1

        self.update_group_list()

    def on_page_up(self, *_):
        """The page up button has been pressed"""
        if self.total_pages == 1:
            # Theres only one page....
            return

        # Make the page system rotate around the end
        if self.current_page == self.total_pages:
            self.current_page = 1
        else:
            self.current_page += 1

        self.update_group_list()

    def on_page_first(self):
        """Go to first page button pressed"""
        if self.current_page != 1:
            self.current_page = 1
            self.update_group_list()

    def on_page_last(self):
        """Go to last page button pressed"""
        last_page = self.total_pages
        if self.current_page != last_page:
            self.current_page = last_page
            self.update_group_list()

    # region Scripts
    def enable_scripts(self):
        """Turn on Auto-select, with a menu of the user's scripts. See pixmatch.gui.scripts"""
        self.script_menu = QtWidgets.QMenu(self)
        self.script_menu.aboutToShow.connect(self.list_scripts)  # So it always has the scripts that are there now
        for autoselect in (self.autoselect_action, self.autoselect_btn):
            autoselect.setMenu(self.script_menu)
            autoselect.setEnabled(True)

    def list_scripts(self):
        """Fill the Auto-select menu"""
        self.script_menu.clear()
        for file in sorted(SCRIPTS_FOLDER.glob("*.py")):
            entry = self.script_menu.addAction(file.stem.replace("&", "&&"))  # One "&" would underline a letter
            entry.setEnabled(self.processor is not None)
            entry.triggered.connect(lambda _=False, file=file: self.on_script(file))

        self.script_menu.addSeparator()
        folder = QtCore.QUrl.fromLocalFile(str(SCRIPTS_FOLDER))
        self.script_menu.addAction("Open scripts folder").triggered.connect(
            lambda _=False: QtGui.QDesktopServices.openUrl(folder),
        )
        self.script_menu.addAction("Un-select everything").triggered.connect(
            lambda _=False: self.mark_paths(list(self.file_states), SelectionValues.KEEP),
        )

    def on_script(self, file: Path):
        """A script has been chosen, so run it on the groups found so far, mark what it says, and show what it did"""
        with self.processor.paused():
            groups = [group.matches for group in self.processor.matches]
            result = run_script(file, groups, self.processor.infos, self.file_states)
            for path, state in result.marks.items():
                self.set_file_state(path, state)

            self.update_selection_states()
            to_delete = [path for path, state in result.marks.items() if state == SelectionValues.DELETE]
            size = human_bytes(sum(self.processor.infos[path].file_size for path in to_delete))

        if result.error:
            popup_text = f"{file.stem} stopped, so it didn't mark anything.\n\n{result.error}"
        else:
            popup_text = f"{file.stem} marked {len(to_delete)} images to delete ({size})"
            if len(result.marks) > len(to_delete):
                popup_text += f" and {len(result.marks) - len(to_delete)} others"

            popup_text += f", in {result.groups_marked} of {len(groups)} groups.\n"
            if result.groups_spared:
                popup_text += f"Left {result.groups_spared} groups alone, since every copy in them would be deleted.\n"

            if not self.processor.is_finished():
                popup_text += "The scan isn't finished, so more images can still be added to these groups.\n"

            popup_text += "\nNothing is deleted until you press Delete."

        dlg = QtWidgets.QMessageBox(self)
        dlg.setWindowTitle("Auto-select")
        dlg.setTextFormat(QtCore.Qt.TextFormat.PlainText)  # An error can have something in it that looks like HTML
        dlg.setText(popup_text)
        dlg.setDetailedText(result.output)
        dlg.exec()
    # endregion

    # region "mark" methods
    #   These mark the currently open file in the view area to something, typically used by the status bar items
    def mark_unmark(self, target_path: ZipPath | None = None):
        """Unmark a file (mark as keep)"""
        self.change_file_state(target_path or self.image_view_area.current_path, SelectionValues.KEEP)

    def mark_delete(self, target_path: ZipPath | None = None):
        """Mark a file as delete"""
        self.change_file_state(target_path or self.image_view_area.current_path, SelectionValues.DELETE)

    def mark_ignore(self, target_path: ZipPath | None = None):
        """Mark a file as ignore"""
        self.change_file_state(target_path or self.image_view_area.current_path, SelectionValues.IGNORE)

    def mark_move(self, target_path: ZipPath | None = None):
        """Prompt for a destination and mark a file to be moved."""

        path = target_path or self.image_view_area.current_path

        if not path or path.is_zip:
            return

        current_file = path.path_obj
        if not current_file.exists():
            return

        destination, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Move file",
            str(current_file),
        )

        if not destination:
            return

        destination_path = Path(destination)
        if destination_path == current_file:
            logger.info("Marking file as keep because it is the same file...")
            self.change_file_state(path, SelectionValues.KEEP)
            return

        self.change_file_state(path, SelectionValue(SelectionState.MOVE, (destination_path, )))

    def set_file_state(self, path: ZipPath, state: SelectionValue):
        """
        Set the state of a single file. Every state change should go through here.

        Files are only marked for delete or move while they are in a match group (i.e. they have a duplicate, and their
            group isn't hidden), so bulk actions like "Delete folder" can't reach files that have no duplicate,
            or that are hidden.
        Files in zips are read-only, so they are never marked for delete or move:
            processing them would act on the zip itself, not the file inside it.
        """
        if state.state in {SelectionState.DELETE, SelectionState.MOVE}:
            if path.is_zip:
                return

            hash_ = self.processor._reverse_hashes.get(path)
            if hash_ is None or self.processor._hashes[hash_].match_i is None:
                return

        self.file_states[path] = state

    def mark_paths(self, paths: Iterable[ZipPath], state: SelectionValue):
        """
        Mark several files as a particular state, then update the tiles.

        Processing is paused while `paths` is iterated, so it can be one of the processor's lists. A generator over the
            processor's data must be made inside a `with self.processor.paused():` block too, since a generator
            expression takes its iterator over that data as soon as it's made (and it could change before the pause).
        """
        if not self.processor:
            return

        with self.processor.paused():
            for path in paths:
                self.set_file_state(path, state)

            self.update_selection_states()

    def mark_group(self, path, selection: SelectionValue):
        """Mark all files in a group with path as a particular state"""
        if not path:
            return

        hash_ = self.processor._reverse_hashes[path]
        self.mark_paths(self.processor._hashes[hash_].matches, selection)

    def mark_ignore_group(self, target_path: ZipPath | None = None):
        """Mark all files in a group as ignore"""
        self.mark_group(target_path or self.image_view_area.current_path, SelectionValues.IGNORE)

    def mark_delete_group(self, target_path: ZipPath | None = None):
        """Mark all files in a group as delete"""
        self.mark_group(target_path or self.image_view_area.current_path, SelectionValues.DELETE)

    def mark_unmark_group(self, target_path: ZipPath | None = None):
        """Mark all files in a group as keep"""
        self.mark_group(target_path or self.image_view_area.current_path, SelectionValues.KEEP)

    def mark_column(self, path: ZipPath, selection: SelectionValue):
        """Mark all tiles on the page in the same column as a file's tile as a particular state"""
        column_i = self.duplicate_group_list.column_of(path)
        if column_i is None:
            return

        self.mark_paths(
            (row.tiles()[column_i].path for row in self.duplicate_group_list._rows if column_i < len(row)),
            selection,
        )

    # TODO: Make target_path optional and use the image in the view area without one, like the other mark methods.
    #    This would allow me to add these options to the menu bar but honestly...
    #    I'm fine with them just being in the context menu...
    def mark_ignore_column(self, target_path: ZipPath):
        """Mark all files in a column as ignore"""
        self.mark_column(target_path, SelectionValues.IGNORE)

    def mark_delete_column(self, target_path: ZipPath):
        """Mark all files in a column as delete"""
        self.mark_column(target_path, SelectionValues.DELETE)

    def mark_unmark_column(self, target_path: ZipPath):
        """Mark all files in a column as keep"""
        self.mark_column(target_path, SelectionValues.KEEP)

    def mark_zip(self, target_path: ZipPath, state: SelectionValue):
        """Mark all files in a zip"""
        if not target_path or target_path.path_obj.suffix.lower() != '.zip':
            return

        # Paused before the generator is made, like in mark_folder
        with self.processor.paused():
            self.mark_paths((p for p in self.processor._reverse_hashes if p.path == target_path.path), state)

    def mark_ignore_zip(self, target_path: ZipPath | None = None):
        """Mark all files in a zip as ignore"""
        current_zip_path = target_path or self.image_view_area.current_path
        self.mark_zip(current_zip_path, SelectionValues.IGNORE)

    def mark_unmark_zip(self, target_path: ZipPath | None = None):
        """Mark all files in a zip as keep"""
        current_zip_path = target_path or self.image_view_area.current_path
        self.mark_zip(current_zip_path, SelectionValues.KEEP)

    def mark_folder(self, path: ZipPath, selection: SelectionValue):
        """
        Mark all files in a folder as a particular state.

        Only duplicates can be marked for delete (see set_file_state),
            so deleting a folder never deletes the files in it that have no duplicate.
        """
        if not path:
            return

        path = path.path_obj
        if not path.is_dir():
            path = path.parent

        # Paused before the generator is made, since it takes its iterator over the processor's data straight away
        with self.processor.paused():
            self.mark_paths((p for p in self.processor._reverse_hashes if p.path_obj.parent == path), selection)

    def mark_ignore_folder(self, target_path: ZipPath | None = None):
        """Mark all files in a folder as ignore"""
        self.mark_folder(target_path or self.image_view_area.current_path, SelectionValues.IGNORE)

    def mark_delete_folder(self, target_path: ZipPath | None = None):
        """Mark all files in a folder as delete"""
        self.mark_folder(target_path or self.image_view_area.current_path, SelectionValues.DELETE)

    def mark_unmark_folder(self, target_path: ZipPath | None = None):
        """Mark all files in a folder as keep"""
        self.mark_folder(target_path or self.image_view_area.current_path, SelectionValues.KEEP)
    # endregion

    def update_group_list(self):
        """Update the duplicate group list"""
        self.image_view_area.clear()

        row_count = self.duplicate_group_list._max_rows
        page_start = (self.current_page - 1) * row_count
        with self.processor.paused():
            # The page is built from the processor's data as it is now, which has the changes of every event sent so
            #   far. So events that are still queued are skipped when they arrive, by their seq. Later events are
            #   added to the page, and their groups' numbers (match_i) are current: groups are only renumbered by
            #   removing files, and that always rebuilds the page after.
            #   The groups are copied, since they keep changing after this
            self._page_seq = self.processor.events_sent
            groups = [list(m.matches) for m in self.processor.matches[page_start:page_start + row_count]]

        self.duplicate_group_list.set_groups(groups)
        self.update_selection_states()
        self.duplicate_group_list.update_page_indicator(self.current_page, self.total_pages)

    def change_file_state(self, path: ZipPath, state: SelectionValue):
        """A tile has been clicked and the match state was changed"""
        if not path:
            # The Edit menu acts on the image being previewed, and there isn't one: no image has been hovered over
            #   since the app started or the preview was last cleared (e.g. by changing page)
            return

        current_file_state = self.file_states.get(path, SelectionValues.KEEP)
        if current_file_state not in STATE_ORDER and not _prompt_move_clear(self, current_file_state.state):
            return

        self.set_file_state(path, state)
        self.update_selection_states()

    def on_tile_hover(self, path: ZipPath):
        """A tile has been hovered over, so handle that logic"""
        self.image_view_area.set_image(path)
        # Its duplicates are what's most likely to be looked at next, so read them in the background too
        self.image_view_area.prefetch(self.duplicate_group_list.group_around(path))
        self.mark_delete_menu.setEnabled(not path.is_zip)
        self.mark_delete_group_menu.setEnabled(not path.is_zip)
        self.mark_delete_folder_menu.setEnabled(not path.is_zip)
        self.mark_move_menu.setEnabled(not path.is_zip)
        self.mark_ignore_zip_menu.setEnabled(path.is_zip)

    def on_match_state_changed(self, path: ZipPath, state):
        """A tile has been clicked and the match state was changed"""
        self.set_file_state(path, state)

    def on_tile_menu_action(self, action: str, path: ZipPath):
        """An entry in a tile's context menu that's handled here was chosen, see ThumbnailTile.menuAction"""
        handlers = {
            "move": self.mark_move,
            "delete_group": self.mark_delete_group,
            "delete_column": self.mark_delete_column,
            "delete_folder": self.mark_delete_folder,
            "ignore_group": self.mark_ignore_group,
            "ignore_column": self.mark_ignore_column,
            "ignore_folder": self.mark_ignore_folder,
            "ignore_zip": self.mark_ignore_zip,
            "unmark_group": self.mark_unmark_group,
            "unmark_column": self.mark_unmark_column,
            "unmark_folder": self.mark_unmark_folder,
            "unmark_zip": self.mark_unmark_zip,
        }
        handlers[action](path)

    def update_selection_states(self, selections: dict | None = None):
        """Update the states of the selection in the duplicate list view"""
        selections = selections or self.file_states

        for group in self.duplicate_group_list._rows:
            for tile in group.tiles():
                set_state = selections.get(tile.path)
                if set_state:
                    tile.silent_set_state(set_state)

    # region File Path Selection display
    def build_file_path_selection_display(self):
        """
        Build the file path selection display,
            which shows the selected file paths and the controls to add/remove them and re-order them

        Returns:
            QtWidgets.QHBoxLayout: The file path selection display with associated controls in a layout
        """
        # TODO: I need better icons here but I can't find the "in"/"out" icons in VP execution data...

        # region Selected File Path sort controls
        file_path_up_control = QtWidgets.QPushButton("^+")
        file_path_up_control.setSizePolicy(MAX_SIZE_POLICY)
        file_path_up_control.clicked.connect(self.file_path_up_clicked)
        file_path_down_control = QtWidgets.QPushButton("V-")
        file_path_down_control.setSizePolicy(MAX_SIZE_POLICY)
        file_path_down_control.clicked.connect(self.file_path_down_clicked)

        file_path_sort_controls = QtWidgets.QVBoxLayout()
        file_path_sort_controls.setContentsMargins(NO_MARGIN)
        file_path_sort_controls.addWidget(file_path_up_control)
        file_path_sort_controls.addWidget(file_path_down_control)
        # endregion

        # region Selected File Path selection controls
        file_path_in_control = QtWidgets.QPushButton(">+")
        file_path_in_control.setSizePolicy(MAX_SIZE_POLICY)
        file_path_in_control.clicked.connect(self.file_path_in_clicked)
        file_path_out_control = QtWidgets.QPushButton("<-")
        file_path_out_control.setSizePolicy(MAX_SIZE_POLICY)
        file_path_out_control.clicked.connect(self.file_path_out_clicked)

        file_path_io_controls = QtWidgets.QVBoxLayout()
        file_path_io_controls.setContentsMargins(NO_MARGIN)
        file_path_io_controls.addWidget(file_path_in_control)
        file_path_io_controls.addWidget(file_path_out_control)
        # endregion

        self.selected_file_path_display = QtWidgets.QListWidget()

        file_path_controls = QtWidgets.QHBoxLayout()
        file_path_controls.setContentsMargins(NO_MARGIN)
        file_path_controls.addWidget(QtWidgets.QWidget(layout=file_path_io_controls, maximumWidth=50))
        file_path_controls.addWidget(self.selected_file_path_display)
        file_path_controls.addWidget(QtWidgets.QWidget(layout=file_path_sort_controls, maximumWidth=50))
        return file_path_controls

    def file_path_up_clicked(self, _):
        """Move the selected directory up in the ordering"""
        # TODO: If the path has already been loaded for processing in the processor, then this won't do much
        for selected_index in self.selected_file_path_display.selectedIndexes():
            row = selected_index.row()
            if row == 0:
                continue

            item = self.selected_file_path_display.takeItem(row)
            self.selected_file_path_display.insertItem(row - 1, item)
            self.selected_file_path_display.setCurrentIndex(self.selected_file_path_display.indexFromItem(item))

    def file_path_down_clicked(self, _):
        """Move the selected directory down in the ordering"""
        # TODO: If the path has already been loaded for processing in the processor, then this won't do much
        for selected_index in self.selected_file_path_display.selectedIndexes():
            row = selected_index.row()
            if row == self.selected_file_path_display.count() - 1:
                continue

            item = self.selected_file_path_display.takeItem(row)
            self.selected_file_path_display.insertItem(row + 1, item)
            self.selected_file_path_display.setCurrentIndex(self.selected_file_path_display.indexFromItem(item))

    def file_path_in_clicked(self, _):
        """Add the selected directory, and add to processing if processing has been started"""
        selected_indexes = self.file_system_view.selectedIndexes()
        for index in selected_indexes:
            info = self.file_system_view.model().fileInfo(index)
            target_path = info.filePath()
            self.selected_file_path_display.addItem(target_path)

            # A scan that is in progress is told about the folder, even a paused one (it gets to the folder once it's
            #   resumed). With no scan in progress, the next one starts with every folder listed
            if self.processor and not self.processor.is_finished():
                self.processor.add_path(target_path)

    def file_path_out_clicked(self, _):
        """Move the selected directory out of processing"""
        for selected_index in self.selected_file_path_display.selectedIndexes():
            selected_item = self.selected_file_path_display.takeItem(selected_index.row())

            if self.processor:
                self.processor.remove_path(selected_item.text())
                self.update_group_list()
                self.update_labels()

    def file_paths_selected(self):
        """Get the file paths selected in the selected file path display"""
        return [
            self.selected_file_path_display.item(i).text()
            for i in range(self.selected_file_path_display.count())
        ]
    # endregion

    # region Image View area (bottom-right)
    def build_image_view_area(self):
        """Build the image view area. Fairly simple now that the widget does most of the work"""
        self.preview_resized.changed.connect(self.preview_resized_changed)
        self.image_view_area = ImageViewPane()
        return self.image_view_area

    def preview_resized_changed(self):
        """The preview sizing option has changed"""
        self.image_view_area.set_index(int(not self.preview_resized.isChecked()))
    # endregion

    def build_statusbar(self) -> None:
        """Creates a simple status bar for hints and counts."""
        sb = QtWidgets.QStatusBar()
        self.setStatusBar(sb)
        self.count_label = QtWidgets.QLabel("No groups loaded")
        sb.addPermanentWidget(self.count_label)

    def safe_to_delete(self, marked: set[ZipPath]) -> set[ZipPath]:
        """
        Find which of the files marked for delete can be deleted without losing the last copy of their image.

        An unmarked copy isn't always one that will be left. It may have been deleted or moved outside of the app since
            the scan. Or it can be the same file, if the scan reached it by two paths: through a link to its folder, or
            because the folder was listed twice by different names (like a drive letter, and the network path it's for).
        If every image in a group is marked, they're all meant to go, so they're all safe.

        Returns:
            set[ZipPath]: The files that are safe to delete. Files that couldn't be looked up aren't in it.
        """
        hashes = {self.processor._reverse_hashes[file] for file in marked if file in self.processor._reverse_hashes}
        groups = [self.processor._hashes[hash_].matches for hash_ in hashes]
        safe = {image for group in groups if marked.issuperset(group) for image in group}

        groups = [group for group in groups if not marked.issuperset(group)]
        found = look_up(image for group in groups for image in group)
        for group in groups:
            deleting = [image for image in group if image in marked and image in found]
            ids = Counter(file_id(found[image]) for image in deleting)
            # An unmarked copy will be left if it's a different file. It will be too if it's the same file, but the file
            #   has more hard links than are being deleted
            if any(ids[file_id(found[image])] < max(found[image].st_nlink, 1)
                   for image in group if image not in marked and image in found):
                safe.update(deleting)

        return safe

    def delete_file(self, path: Path) -> int:
        """
        Delete a file, or send it to the recycle bin if that option is set.

        Returns:
            int: The size of the file that was deleted.
        """
        file_size = path.stat().st_size
        if self.recycle:
            logger.info("Moving to recycle: %s", path)
            send2trash(path)
        else:
            logger.info("Deleting %s", path)
            path.unlink()

        return file_size

    def recycle_files(self, files: Sequence[ZipPath]) -> dict[ZipPath, int]:
        """
        Send files to the recycle bin together. On Windows this takes a third of the time of sending them one by one.

        If one of them can't be recycled (like a file that's open in another program), the files after it aren't either.
            So any file that this doesn't return should be tried again on its own, with delete_file.

        Returns:
            dict[ZipPath, int]: The files that were recycled, and their sizes.
        """
        found = look_up(files)
        files = list(found)  # Without the ones that are gone already, since even one keeps the rest from being recycled
        recycled = {}
        for start in range(0, len(files), RECYCLE_BATCH):
            batch = files[start:start + RECYCLE_BATCH]
            for file in batch:
                logger.info("Moving to recycle: %s", file)

            try:
                send2trash([file.path for file in batch])
            except OSError as e:
                logger.info("Not all of those files could be recycled together: %s", e)
                # It stopped at one of them, so only the files before that one are gone. If a network drive drops out,
                #   its files seem gone too, but then so do their folders
                batch = [file for file in batch if not file.path_obj.exists() and file.path_obj.parent.exists()]

            recycled.update((file, found[file].st_size) for file in batch)

        return recycled

    def move_file(self, source: Path, destination: Path) -> Path:
        """
        Move a file, replacing any file already at the destination.

        Returns:
            Path: Where the file was moved to.
        """
        if destination.is_dir():
            destination /= source.name

        if destination.is_file() and not destination.samefile(source):
            # The user agreed to replace this when choosing the destination, but still respect the recycle bin option
            self.delete_file(destination)

        destination.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Moving %s to %s", source, destination)
        shutil.move(str(source), str(destination))
        return destination

    def process_file_states(self, states: set[SelectionState] | None = None):
        """Process the set file states"""
        if not self.processor:
            return

        is_paused = self.processor.conditional_pause()
        self.image_view_area.clear()
        # Previews and thumbnails are read in the background with their files open, and Windows won't delete or move an
        #   open file
        self.image_view_area.release_files()
        self.duplicate_group_list.release_files()

        states = set(states or {SelectionState.DELETE, SelectionState.IGNORE, SelectionState.MOVE})
        states.add(SelectionState.KEEP)
        to_process = {k: v for k, v in self.file_states.items() if v.state in states}
        to_delete = [k for k, v in to_process.items() if v.state == SelectionState.DELETE and not k.is_zip]

        file_size_deleted = 0
        file_count_deleted = 0
        file_count_ignored = 0
        file_count_moved = 0
        processed_files = set()
        failed_files = []
        kept_files = []
        skipped_files = []

        try:
            # One paused() block for every file, so the processor renumbers its groups once, not once per file
            with self.processor.paused():
                safe = self.safe_to_delete(set(to_delete))
                recycled = self.recycle_files([file for file in to_delete if file in safe]) if self.recycle else {}
                # Files are deleted before any are moved, since a file can be moved to where a deleted one was
                for file, set_state in sorted(to_process.items(), key=lambda x: x[1].state != SelectionState.DELETE):
                    if file in processed_files:
                        continue

                    if set_state.state == SelectionState.KEEP:
                        processed_files.add(file)
                        continue

                    if file.is_zip and set_state.state in {SelectionState.DELETE, SelectionState.MOVE}:
                        # set_file_state never allows this, but acting on file.path_obj would delete or move the WHOLE
                        #   zip
                        logger.warning("Refusing to %s %s, files in zips are read-only", set_state.state.value, file)
                        processed_files.add(file)
                        continue

                    if file not in self.processor._reverse_hashes and set_state.state != SelectionState.IGNORE:
                        # Its folder was removed from the scan after it was marked, so leave the file alone
                        logger.info("Skipping %s, it is no longer part of the scan", file)
                        skipped_files.append(file)
                        processed_files.add(file)
                        continue

                    if set_state.state not in {SelectionState.DELETE, SelectionState.IGNORE, SelectionState.MOVE}:
                        raise NotImplementedError(f"Unknown state {set_state.state.value}")

                    try:
                        if set_state.state == SelectionState.DELETE:
                            if file not in safe and file.path_obj.exists():
                                # Leave it marked, so it can be found and checked
                                logger.warning("Kept %s: its unmarked copies are missing, or are the same file", file)
                                kept_files.append(file)
                                continue

                            try:
                                size = recycled[file] if file in recycled else self.delete_file(file.path_obj)
                                file_size_deleted += size
                                file_count_deleted += 1
                            except FileNotFoundError:
                                logger.info("File already deleted: %s", file)

                            self.processor.remove(file)
                            self.image_view_area.forget(file)
                        elif set_state.state == SelectionState.IGNORE:
                            self.processor.ignore(file)
                            file_count_ignored += 1
                        else:  # SelectionState.MOVE
                            # Resolved, like the paths of the scan are
                            destination = self.move_file(file.path_obj, Path(set_state.args[0])).resolve()
                            # The file isn't at its old path anymore, and a file it replaced may have a preview kept
                            self.image_view_area.forget(file)
                            self.image_view_area.forget(ZipPath(str(destination)))

                            # If this replaced a file that was marked too, that marking doesn't apply to this file
                            processed_files.add(ZipPath(str(destination)))

                            if any(_is_under(Path(f).expanduser().resolve(), destination)
                                   for f in self.file_paths_selected()):
                                self.processor.rename(file, ZipPath(str(destination)))
                            else:
                                # This file is no longer in a selected folder! So remove it from the matching
                                self.processor.remove(file)
                                file_count_ignored += 1
                            file_count_moved += 1
                    except OSError as e:
                        # e.g. the file is open in another program. Leave it marked so it can be tried again
                        logger.warning("Failed to %s %s: %s", set_state.state.value, file, e)
                        failed_files.append(file)
                    else:
                        processed_files.add(file)
        finally:
            # Clear the states which we have processed
            self.file_states = {k: v for k, v in self.file_states.items() if k not in processed_files}

            # If total pages has decreased passed the current page, then make sure to set the current page
            self.current_page = min(self.current_page, self.total_pages)

            # Update the GUI:
            self.deleted_files_size += file_size_deleted
            self.deleted_files_count += file_count_deleted
            self.update_labels()
            self.update_group_list()

            # Resume processing
            self.processor.conditional_resume(is_paused)

        # region Final status popup
        popup_text = ""

        if file_count_deleted:
            popup_text += f"Deleted {file_count_deleted} files for a savings of {human_bytes(file_size_deleted)}.\n"

        if file_count_ignored:
            popup_text += f"Removed {file_count_ignored} files from matching.\n"

        if file_count_moved:
            popup_text += f"Moved {file_count_moved} file.\n"

        if failed_files:
            popup_text += f"Failed to process {len(failed_files)} files (see the log), they are still marked.\n"

        if kept_files:
            popup_text += f"Kept {len(kept_files)} files with no other copy (see the log), they are still marked.\n"

        if skipped_files:
            popup_text += f"Skipped {len(skipped_files)} files which are no longer part of the scan.\n"

        if popup_text:
            dlg = QtWidgets.QMessageBox(self)
            dlg.setWindowTitle("Result")
            dlg.setText(popup_text)
            dlg.exec()
        # endregion

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Stop the processor if closing, and confirm close if there is data loaded"""
        if self.processor:
            if len(self.processor.matches) and not self.confirm_close():
                # There IS data loaded and user said NO to exiting
                event.ignore()
                return

            # Stop the scan (even a paused one), and wait for its thread to stop. Otherwise the thread pool would wait
            #   for that thread as Python shuts down, and by then the thread can't run to finish, so the app would hang
            self.processor.finish()
            self._threadpool.waitForDone()

        event.accept()

    def confirm_close(self) -> bool:
        """
        Show a confirmation dialog asking if the user really wants to close.

        Returns:
            True if the user confirmed closing; False to keep the app open.
        """
        return self.exit_warning.exec() == QtWidgets.QMessageBox.StandardButton.Yes
