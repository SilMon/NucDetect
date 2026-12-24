import math
import multiprocessing
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = "2"
import re
import shutil
import sys
import threading
import time
import traceback
import warnings
# TODO Remove before final release
# Ensure the project root (parent of this file's directory) is importable,
# so this file can be run directly regardless of the current working directory.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from threading import Thread
from typing import Union, Dict, Iterable, List, Optional, Sequence, Tuple, Any, Callable

# --- Import order below is load-bearing: TensorFlow MUST be imported before PyQt5 ---------
# On Windows, loading Qt's DLLs first exhausts the process' static TLS budget. TensorFlow's
# native runtime is then unable to initialise and the import fails with:
#     ImportError: DLL load failed while importing _pywrap_tensorflow_internal
#     _pywrap_tensorflow_common.dll: INITIALIZATION FAILED (0x45A / ERROR_DLL_INIT_FAILED)
# The accompanying diagnostic blames AVX2/the Visual C++ Redistributable; both are red
# herrings. Importing TensorFlow first claims its TLS slots and the conflict disappears.
# Do NOT move this below the PyQt5 imports, and do not let an import sorter reorder it.
import tensorflow  # noqa: F401  (unused by name; imported solely to fix DLL load order)

import PyQt5
import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets
from PyQt5 import uic
from PyQt5.QtCore import QSize, pyqtSignal, QItemSelectionModel, QSortFilterProxyModel, QModelIndex, \
    QAbstractListModel, QTimer, Qt
from PyQt5.QtGui import QStandardItemModel, QStandardItem, QPixmap
from PyQt5.QtWidgets import QMainWindow, QFileDialog, QHeaderView, QDialog, QSplashScreen, \
    QMessageBox, QAbstractItemView

from core.Detector import Detector
from core.logging_config import configure_logging, get_logger, init_worker_logging, log_messages
from core.progress import ProgressReporter, stage_bounds, ELLIPSE, DATABASE, TABLE
from core.roi.ROI import ROI
from core.roi.ROIHandler import ROIHandler
from core.settings_types import RunSettings
import sqlite3

from core.database import selection as db_selection
from core.database import experiments, migration, schema_version
from core.database.connections import Connector, Requester, Inserter, StoredROI
from gui.definitions.icons import Icon, Color
from core.detector_modules.ImageLoader import ImageLoader
from gui.dialogs.data import Editor, ExperimentDialog, StatisticsDialog, DataExportDialog
from gui.dialogs.selection import ExperimentSelectionDialog
from gui.dialogs.settings import AnalysisSettingsDialog, ImageScaleDialog, SettingsDialog
from gui import Paths as gpaths
from gui import Util
PyQt5.QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, False)
PyQt5.QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, False)
pg.setConfigOptions(imageAxisOrder='row-major')
# Reference to the main window, needed to report errors of worker threads. Set by main()
_MAIN_WINDOW = None
LOGGER = get_logger(__name__)

#: What ``prg_bar`` shows when no countdown is running -- QProgressBar's own default, spelled out
#: because ``_set_eta`` has to restore it. ``%p`` is the percentage; the second ``%`` is literal.
PROGRESS_FORMAT = "%p%"

#: The countdown, appended to the bar's own text while an analysis is running. It lives INSIDE the
#: bar rather than in a widget beside it, which is the second arrangement this has had: a separate
#: label was added on 2026-09-20 and removed on 2026-09-21, because a label in a row with the bar
#: takes its width from the bar permanently. Measured at a 1280 px window: the bar lost 116 px
#: while idle -- an empty QLabel still occupies its minimumWidth, and nothing hid it -- and 201 px
#: while the countdown had text, so the bar visibly stepped narrower when a run started.
ETA_FORMAT = PROGRESS_FORMAT + "  |  ETA {hours:02d}h:{minutes:02d}m:{seconds:02d}s"
# If set, a ui operation running off the GUI thread raises instead of only being logged. Meant for
# tests and debug runs -- in production a wrong thread should not turn into a hard crash by itself
STRICT_THREAD_AFFINITY = os.environ.get("NUCDETECT_STRICT_THREAD_AFFINITY", "") == "1"
# Steps the progress bar is driven at during an analysis. _set_progress truncates the bar value to
# an int, so the maximum of 100 used elsewhere is too coarse for the sub-stage emits inside nucleus
# extraction -- several of them would land on the same integer and the bar would still look stuck
PRG_RESOLUTION = 1000
# Role the precomputed sort key of a result table cell is stored under
SORT_ROLE = Qt.UserRole
# The result table holds one row per CHANNEL per nucleus. These two columns are the only ones whose
# value belongs to the channel rather than to the nucleus -- Requester.get_table_data_for_image
# builds one nucleus-level row and appends (channel, focus count) to a copy of it per channel, so
# everything else, Co-Localization included, is computed once per nucleus and merely repeated.
# Columns are classified by NAME and never by index: the experiment view inserts a "Group" column at
# index 2, which shifts every index after it.
CHANNEL_LEVEL_COLUMNS = frozenset({"Channel", "Foci"})
# The column whose repeated value identifies a nucleus, used to decide which rows may be merged
NUCLEUS_KEY_COLUMN = "ROI ID"
# Splits a text into its digit and non-digit runs
_DIGIT_RUN = re.compile(r"(\d+)")
# Sort keys are tuples of uniform (kind, number, text) triples. The uniform shape is what keeps a
# numeric run from ever being compared against a text run, which would raise a TypeError
_NUMERIC_PART = 0
_TEXT_PART = 1
# The Detector a worker process analyses with. One per process, built by _init_worker and reused for
# every image that process handles -- see _analyse_in_worker for why this is a module global
_WORKER_DETECTOR = None


def _init_worker() -> None:
    """
    Function to prepare a batch-analysis worker process

    Installed as the ProcessPoolExecutor initializer, so it runs exactly once per process. It does
    two things, both of which have to happen there rather than per task:

    * silences logging in this process -- the parent owns the log file and worker messages come back
      with the result instead (see core.logging_config.init_worker_logging);
    * builds the one Detector this process will use.

    :return: None
    """
    init_worker_logging()
    global _WORKER_DETECTOR
    _WORKER_DETECTOR = Detector()


def _analyse_in_worker(task: Tuple[str, Dict, bool]) -> Dict:
    """
    Function to analyse one image inside a worker process

    A module-level function taking a single tuple, which is what makes this arrangement work at all:
    passing a *bound* method to ``map`` pickles the object it is bound to, so the previous
    ``e.map(self.detector.analyse_image, ...)`` shipped a whole Detector across the process boundary
    once per image. A module-level function pickles as a name, so nothing but the arguments travels.

    Reusing one Detector for every task is safe because ``analyse_image`` already leaves no state
    behind: it calls ``release_transient_state`` at both ends, and clears its message buffer when
    ``save_log`` is False. Those two were written for the per-task copy and are what make a
    process-lifetime instance equivalent.

    :param task: The image path, the analysis settings, and whether the worker writes the log itself
    :return: The analysis result, as returned by Detector.analyse_image
    """
    path, settings, save_log = task
    return _WORKER_DETECTOR.analyse_image(path, settings, save_log)


def create_sort_key(text: Union[str, None]) -> Tuple[Tuple[int, float, str], ...]:
    """
    Function to create the key a result table cell is sorted by.

    Every cell of the result table holds a preformatted string, so comparing the displayed text
    would order "100.00" before "9.00" and the group "10 mikM" before "5 mikM". A cell that is a
    number as a whole -- including decimals and signs -- therefore compares numerically, every
    other cell compares run by run: digit runs numerically, the rest case-insensitively.

    :param text: The displayed text of the cell
    :return: The sort key, comparable against every other key created by this function
    """
    text = str(text) if text is not None else ""
    number = _to_finite_float(text)
    if number is not None:
        key = [(_NUMERIC_PART, number, "")]
    else:
        key = []
        for part in _DIGIT_RUN.split(text):
            if not part:
                continue
            if part.isdigit():
                key.append((_NUMERIC_PART, float(part), ""))
            else:
                key.append((_TEXT_PART, 0.0, part.casefold()))
    # Last resort tiebreak. Without it "img_1" and "img_01" -- or "5.0" and "5.00" -- share a key,
    # and since the sorting is stable, equal keys keep their source order in BOTH directions, i.e.
    # reversing the sort would not reverse those rows
    key.append((_TEXT_PART, 0.0, text.casefold()))
    return tuple(key)


def _to_finite_float(text: str) -> Union[float, None]:
    """
    Function to convert the given text to a float, if it describes one in full

    :param text: The text to convert
    :return: The converted number, None if the text is not a finite number
    """
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    # nan compares False against everything, which would silently destroy the ordering. Neither it
    # nor inf are values this table can hold, so both are sorted as text
    return number if math.isfinite(number) else None


class NucDetect(QMainWindow):
    """
    Created on 11.02.2019
    @author: Romano Weiss
    """
    prg_signal = pyqtSignal(str, float, float, str)
    selec_signal = pyqtSignal(bool)
    # Wired to add_item_to_list in _connect_signals but currently emitted by nothing -- kept as the
    # thread-safe entry point for adding an image from a worker, which is the only correct way to do
    # it. Signature matches the slot; emit it rather than calling add_item_to_list off the GUI thread
    add_signal = pyqtSignal(str)
    # Signals used to report and recover from errors inside worker threads
    err_signal = pyqtSignal(str, str)
    enable_signal = pyqtSignal(bool)
    # Signals used to apply results computed in a worker thread to the ui. Qt requires all widget
    # and model access to happen on the GUI thread, so workers compute plain data and hand it over
    # here instead of touching the models themselves
    table_signal = pyqtSignal(list, list)
    # The channel pairs the displayed images compared, the pair the table was built with (None for
    # each image's first pair), and whether the view spans several images
    coloc_signal = pyqtSignal(list, object, bool)
    row_signal = pyqtSignal(list)
    status_signal = pyqtSignal(bool)
    # Labels are kept SHORT on purpose. The table has 14 columns, and a header section only shows
    # its sort indicator if the label leaves room for it -- measured before this was shortened,
    # every one of the 13 sections was ~50 px wide against labels needing 52-238 px, so Qt elided
    # every label and clipped every arrow. The user could sort but had no way to see that they had.
    #
    # "Edge" was added 2026-09-15 and is a NUCLEUS-level column: it says whether the nucleus is cut
    # off by the image border, which RW ruled is to be flagged rather than filtered. It is not in
    # CHANNEL_LEVEL_COLUMNS, so it merges across a nucleus's channel rows like every other
    # nucleus-level cell -- that behaviour follows from the header label, not from the position.
    STANDARD_TABLE_HEADER = ["Image Name", "Image ID",
                             "ROI ID", "Center Y",
                             "Center X", "Area [µm²]", "Ellipt. [%]",
                             "Angle [°]", "Maj. [µm]", "Min. [µm]",
                             "Co-Loc. [%]", "Edge", "Channel", "Foci"]

    def __init__(self):
        """
        Constructor of the main window
        """
        QMainWindow.__init__(self)
        # Create working directories
        self.create_required_dirs()
        # Before the first connection, which refuses a database from before schema version 6
        self.offer_conversion()
        # Connect to the active database, create its tables and standard settings if needed.
        # Shared with switch_database on purpose: a switch that built its connectors differently
        # from start-up would work against the default database and fail against a new one
        self.connector = None
        self.req_connector = None
        self._open_connectors()
        # Load the settings from database
        self.settings = self.load_settings()
        # Create detector for analysis
        self.detector = Detector()
        # Initialize needed variables
        self.reg_images = []
        # Guards _connect_signals against double-connecting every slot -- see its docstring
        self._signals_connected = False
        # Contains data for the associated experiment
        self.cur_exp = None
        # The co-localization pair the result table shows, chosen in cmbx_coloc_pair. None means
        # each image's first pair. Read by the worker that builds the table, written on the GUI
        # thread -- a single attribute assignment, so there is no torn state to guard against
        self._coloc_pair: Optional[Tuple[str, str]] = None
        # What the table was last built from, so choosing another pair can rebuild the SAME view:
        # the experiment shown, or None for a single image, which is then _displayed_keys[0]
        self._table_experiment: Optional[str] = None
        # The experiment-membership index of the analysis run in progress. Built BEFORE the run, for
        # the warning, and handed to every save of that run -- so the databases written are exactly
        # the ones the user agreed to. None outside a run; a save then builds its own
        self._run_index: Optional[Dict[str, List[str]]] = None
        # Contains data of the loaded image
        self.cur_img = None
        # Contains the associated roi for the loaded image
        self.roi_cache = None
        # WHICH image roi_cache belongs to. Not the same as cur_img: after an analysis the selection
        # advances to the next image while the table and roi_cache deliberately stay with the one
        # just analysed, so anything pairing pixels with roi has to ask this rather than the
        # selection. Getting that wrong opened the editor on one image's pixels with another's
        # nuclei, and saved edits against the wrong image -- reported from real use 2026-08-22
        self._roi_cache_img: Optional[Dict] = None
        # A list of all loaded image files -> Used for reloading
        self.loaded_files = []
        # Dict to convert md5 image hashes to file names
        self.hash_to_name = {}
        # Timer responsible for lazy loading
        self.update_timer = None
        # Highest bar fraction shown so far during the running analysis, or None when no analysis
        # is in progress. See _set_progress for why the monotonicity clamp is opt-in
        self._prg_floor: Union[float, None] = None
        # Wall-clock instant the running analysis is currently estimated to finish, or None when
        # nothing is being estimated. Set from the ETA the analysis thread reports, and re-set every
        # time a new one arrives -- which is what makes the display jump when the estimate changes
        # and tick down in between, as RW asked for on 2026-09-13
        self._eta_deadline: Union[float, None] = None
        # Drives the countdown. GUI-thread timer: it is created here, in __init__, which runs on the
        # GUI thread, and only _tick_eta touches the label
        self.eta_timer = QTimer()
        self.eta_timer.setInterval(1000)
        self.eta_timer.timeout.connect(self._tick_eta)
        # Timer which polls running data exports. Instance attribute on purpose: as a class
        # attribute it was shared between windows and accumulated one connected slot per export
        self.check_timer = QTimer()
        self.check_timer.setInterval(500)
        # The export dialog whose threads are currently awaited, and when the wait started
        self.export_dialog = None
        self.export_start = None
        self._closing = False
        # Setup UI
        self._setup_ui()
        self.showMaximized()

    @staticmethod
    def create_required_dirs() -> None:
        """
        Method to create the working dirs of this program

        :return: None
        """
        # The directories themselves are created by the module that declares them, so the core
        # works without the GUI. What stays here is the part that is genuinely GUI start-up:
        # seeding a brand-new images folder with the demo image
        created = gpaths.ensure_directories()
        if gpaths.images_path in created:
            shutil.copy2(gpaths.demo_image, os.path.join(gpaths.images_path, "demo.tif"))
        # Databases moved from the NucDetect folder into NucDetect/data on 2026-09-22. A file left
        # behind by an older build is renamed into place -- atomically, since both are under the
        # same directory, so even a 749 MB database moves instantly and its contents are untouched.
        # Announced rather than silent: the user's database appearing to have vanished from where
        # they last saw it is worth one log line
        moved = gpaths.relocate_legacy_database()
        if moved:
            LOGGER.info("Moved the database into the data directory: %s", moved)

    def load_settings(self) -> Dict:
        """
        Method to load the saved Settings

        :return: The loaded settings, keyed by setting name
        """
        settings_sql = self.requester.get_all_settings()
        settings = {}
        for row in settings_sql:
            settings[row[0]] = self.convert_to_type(row[1], row[2])
        return settings

    @staticmethod
    def convert_to_type(value: str, type_: str) -> Union[int, float, str, bool]:
        """
        Method to convert the given value into its specified type

        :param value: The value as string
        :param type_: The type as string
        :return: The converted type
        """
        if type_ == "int":
            return int(value)
        elif type_ == "float":
            return float(value)
        elif type_ == "bool":
            # ANY non-zero number is true, not just 1. A check box stores Qt.CheckState, and
            # Qt.Checked is **2** -- so until 2026-08-22 ticking a box wrote 2 and this read it back
            # as False, because 2 is not in ("1", "true", "yes"). Neither *Quality Check* nor
            # *Logging* could be switched on from the settings dialog once it had been touched, and
            # the dialog showed the box unchecked afterwards. Reported from real use, and confirmed
            # in a live database holding `logging = 2`.
            #
            # The write now stores a bool (Widgets.SettingsCheckBox), but this half is what makes
            # the values ALREADY stored behave -- fixing only the write would leave every such
            # database reading its own settings wrongly for ever
            text = str(value).strip().lower()
            if text in ("true", "yes"):
                return True
            if text in ("false", "no", ""):
                return False
            try:
                return float(text) != 0
            except ValueError:
                # Not a number and not a known word: the honest answer for an unusable value is
                # "off", which is what the old membership test also did
                LOGGER.warning("Setting value %r is not a usable bool -- read as False", value)
                return False
        else:
            return value

    def closeEvent(self, event) -> None:
        """
        Will be called if the program window closes

        :param event: The closing event
        :return: None
        """
        # Guard against re-entry: on_close() pumps the event loop while waiting for exports
        if self._closing:
            event.ignore()
            return
        self._closing = True
        self.on_close()
        event.accept()

    def offer_conversion(self) -> None:
        """
        Method to ask, at start-up, whether databases of an older version are to be converted

        Asked for the databases the program uses on its own: the active one, the standard one, which
        every analysis is written to, and the experiment databases beside it. Any other file is
        converted from the Settings dialog.

        :return: None. A declined or failed conversion leaves the files as they are. Without its
            active database the program cannot start, and opening it says so; an experiment
            database is left out until it is converted -- see experiments.experiment_databases
        """
        outdated = migration.needs_conversion(
            [db_selection.get_active(), experiments.standard()]
            + experiments.experiment_databases(outdated=True))
        if not outdated or not self.confirm_conversion(outdated):
            return
        failures = []
        for found in outdated:
            name = os.path.basename(found.path)
            try:
                done = Util.run_behind_dialog(None, f"Converting {name}...",
                                              lambda path=found.path: migration.convert(path))
                LOGGER.info("Converted %s from schema version %d to %d, copy kept as %s",
                            done.path, done.before, done.after, done.backup)
            except (schema_version.Unconvertible, sqlite3.Error, OSError) as exc:
                LOGGER.exception("Could not convert %s", found.path)
                failures.append(f"{name}: {exc}")
        if failures:
            QMessageBox.warning(self, "Databases not converted",
                                "These databases are unchanged:\n\n" + "\n".join(failures))

    def confirm_conversion(self, outdated: List[migration.Inspection]) -> bool:
        """
        Method to ask whether the given databases are to be converted

        :param outdated: The databases
        :return: True to convert them
        """
        names = "\n".join(f"  - {os.path.basename(x.path)} (version {x.version})" for x in outdated)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowIcon(Icon.get_icon("LOGO"))
        box.setWindowTitle("Convert databases?")
        box.setText(f"These databases were written by an older version of NucDetect and have to be "
                    f"converted before they can be used:\n\n{names}")
        box.setInformativeText("A copy of each is kept beside it, so it can still be opened with "
                               "the older version. Large databases can take several minutes.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.Yes)
        return box.exec() == QMessageBox.Yes

    def switch_database(self, path: str) -> str:
        """
        Method to make another database the one the program works with

        Added 2026-09-22 for RW's per-experiment databases. **This is the whole of a switch**: the
        selection, the connectors and the view all move together, because leaving any one of them
        behind is a program showing one database's images with another's results.

        **THE ORDER BELOW IS LOAD-BEARING.** Existing connections are closed BEFORE the selection
        changes, because a connection keeps talking to the file it was opened on -- SQLite binds
        the file at connect time. Closing afterwards would leave a window in which a dialog
        building its own `Requester()` gets the new database while this window's own connectors
        still hold the old one, and the two would disagree without anything failing.

        **A failed switch returns to where it started.** If the new database cannot be opened, the
        old selection is restored and reconnected, so a mistyped path leaves a working program
        rather than one with no connectors at all.

        :param path: The database to switch to. It need not exist; a new one is created, given the
            schema and stamped with the current version
        :return: The path now in use
        :raises ValueError: if the path is unusable -- see `core.database.selection.set_active`
        """
        self._assert_main_thread("switch_database")
        previous = db_selection.get_active()
        if os.path.abspath(path) == os.path.abspath(previous):
            return previous
        self._close_connectors()
        try:
            db_selection.set_active(path)
            self._open_connectors()
        except Exception:
            # Back to the database that was working. The reconnect is what makes this a rollback
            # rather than a message: without it the window has no connectors and every later action
            # raises somewhere far from here
            LOGGER.exception("Could not switch to %s -- returning to %s", path, previous)
            db_selection.set_active(previous)
            self._open_connectors()
            raise
        LOGGER.info("Switched database to %s", db_selection.describe_active())
        self._refresh_after_switch()
        return db_selection.get_active()

    def _close_connectors(self) -> None:
        """
        Method to commit and close this window's database connections

        Committing first: a switch is not a cancel, and unsaved work belongs to the database being
        left rather than being silently dropped.

        :return: None
        """
        for connector in (self.connector, self.req_connector):
            if connector is None:
                continue
            try:
                connector.commit_changes()
            except sqlite3.DatabaseError:
                # A read-only or already-broken connection cannot commit, and that must not stop
                # the close -- leaking the handle is worse than losing a commit that was never
                # going to happen
                LOGGER.exception("Could not commit before closing %s", connector.path)
            try:
                connector.connection.close()
            except sqlite3.DatabaseError:
                LOGGER.exception("Could not close %s", connector.path)
        self.connector = None
        self.req_connector = None

    def _open_connectors(self) -> None:
        """
        Method to build this window's database connections against the active database

        The same sequence as the constructor, and it is a method so the two cannot drift: a switch
        that skipped `create_tables` would work against the default database and fail against a
        new per-experiment one, which is the case least likely to be tried first.

        :return: None
        """
        self.connector = Connector()
        self.connector.create_tables()
        self.connector.create_standard_settings()
        self.req_connector = Connector(protected=False)
        self.requester = Requester(self.req_connector)
        self.inserter = Inserter(self.connector)

    def _refresh_after_switch(self) -> None:
        """
        Method to bring the view into agreement with the newly selected database

        :return: None
        """
        # Settings live in the database, so a per-experiment one can carry its own
        self.settings = self.load_settings()
        self.roi_cache = None
        self._forget_current_image()
        # The images FOLDER is shared; which of those images the new database knows about is not,
        # so the list is rebuilt rather than kept
        self.reload()
        self.ui.lbl_status.setText(f"Database: {db_selection.describe_active()}")

    def _setup_ui(self) -> None:
        """
        Method to initialize the UI of the main window

        :return: None
        """
        self._initialize_window()
        # Initialization of the image list
        self._initialize_image_list()
        # Initialization of the result table
        self._initialize_result_table()
        # Addition of on click listeners
        self._connect_buttons()
        # Add button icons
        self._set_button_icons()
        self._connect_signals()

    def _initialize_window(self) -> None:
        """
        Method to initialize the window

        :return: None
        """
        # Annotated Any deliberately: PyQt5 ships no stubs for uic, so a type checker reads
        # loadUi's source and infers "Unknown | None" from its baseinstance parameter. Every
        # self.ui.<widget> access is then reported as an error on a possibly-None object
        self.ui: Any = uic.loadUi(gpaths.ui_main, self)
        self.ui.setStyleSheet(Util.load_stylesheet("main.css"))
        # General Window Initialization
        self.setWindowTitle("NucDetect - Focus Analysis Software")
        self.setWindowIcon(Icon.get_icon("LOGO"))
        self.ui.lbl_logo.setPixmap(QPixmap(os.path.join(gpaths.logo_dir, "banner.png")))

    def _initialize_image_list(self) -> None:
        """
        Method to initialize the image list

        :return: None
        """
        self.add_images_from_folder(gpaths.images_path)
        self.img_list_model = ImageListModel(self.ui.list_images, paths=self.loaded_files)
        self.ui.list_images.setModel(self.img_list_model)
        # check_all_item_statuses is bounded by rowCount(), which on this model is the lazy-loading
        # CURSOR -- so it marked the first page and every row fetchMore revealed afterwards stayed
        # unhighlighted, however often the sweep was re-run. Marking on reveal keeps the cost
        # proportional to what is on screen; iterating len(self._paths) instead would build an item
        # and run a query for every image in the folder, which is the work the model exists to avoid
        self.img_list_model.rowsInserted.connect(self.on_rows_revealed)
        self.ui.list_images.selectionModel().selectionChanged.connect(self.on_image_selection_change)
        # SingleSelection: the list was ExtendedSelection -- Qt's default for a QListView, set
        # nowhere deliberately -- so a shift-click range let on_image_selection_change assign
        # cur_img once per selected index, and the LAST row silently won. Every consumer of cur_img
        # assumes one current image, so the ambiguity is removed rather than handled. Analysing a
        # chosen subset is a feature and would need its own control
        self.ui.list_images.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ui.list_images.setWordWrap(True)
        self.ui.list_images.setIconSize(QSize(75, 75))
        self.ui.list_images.verticalScrollBar().valueChanged.connect(self.fetch_more_images_if_needed)

    def _initialize_result_table(self) -> None:
        """
        Method to initialize the result table

        :return: None
        """
        self.res_table_model = QStandardItemModel(self.ui.table_results)
        # The md5 hashes of the image(s) the result table currently shows, and the flag that keeps a
        # PROGRAMMATIC selection change from replacing it.
        self._displayed_keys: List[str] = []
        self._suppress_table_reload = False
        # Initialize the header
        self.res_table_model.setHorizontalHeaderLabels(NucDetect.STANDARD_TABLE_HEADER)
        # Enable sorting
        self.res_table_sort_model = TableFilterModel(self)
        self.res_table_sort_model.setSourceModel(self.res_table_model)
        self.ui.table_results.setModel(self.res_table_sort_model)
        # NOT QHeaderView.Stretch. Stretch divides the width evenly over all 13 columns, which left
        # every section around 50 px -- narrower than every single header label, so Qt elided the
        # text and clipped the sort indicator off the end. Sorting worked and looked like it did
        # not. Sizing to content gives each header the room it needs and lets the table scroll
        # sideways instead, with the last column taking up any slack
        # Interactive rather than ResizeToContents: the widths are set once per fill (see
        # _apply_result_table) instead of being recomputed on every data change, and the user can
        # still drag a column, which ResizeToContents forbids outright
        header = self.ui.table_results.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        # Row banding is the second half of the same problem: without it a reordered table is hard
        # to read as reordered, because nothing marks where one row ends and the next begins
        self.ui.table_results.setAlternatingRowColors(True)
        # Hidden, not renumbered. QStandardItemModel supplies the row numbers and the proxy maps them
        # through, so they follow the SOURCE order: measured after one sort, [3, 4, 5, 6, 1, 2].
        # They were also never a nucleus count, because the table holds one row per channel per
        # nucleus. The merged row blocks carry the grouping now, so the numbers add nothing
        self.ui.table_results.verticalHeader().setVisible(False)
        # Spans are VIEW state and Qt never moves them when the sorting reorders the rows, so they
        # have to be rebuilt on every sort. QTableView connects its own sort slot to this signal
        # first -- setSortingEnabled runs from the .ui, before this method -- and Qt calls slots in
        # connection order, so by the time this one runs the rows are already in their new order
        header.sortIndicatorChanged.connect(self._update_result_table_spans)

    def _connect_buttons(self) -> None:
        """
        Method to connect the buttons to their respective functions

        :return: None
        """
        self.ui.btn_load.clicked.connect(self._show_loading_dialog)
        self.ui.btn_experiments.clicked.connect(self.show_experiment_dialog)
        self.ui.btn_save.clicked.connect(self.save_results)
        self.ui.btn_analyse.clicked.connect(self.analyze)
        self.ui.btn_statistics.clicked.connect(self.show_statistics)
        self.ui.btn_settings.clicked.connect(self.show_settings)
        self.ui.btn_modify.clicked.connect(self.show_modification_window)
        self.ui.btn_analyse_all.clicked.connect(self.analyze_all)
        self.ui.btn_delete_from_list.clicked.connect(self.remove_image_from_list)
        self.ui.btn_clear_list.clicked.connect(self.clear_image_list)
        self.ui.btn_reload.clicked.connect(self.reload)
        self.ui.btn_about.clicked.connect(self.show_about_window)

    def _set_button_icons(self) -> None:
        """
        Method to give the buttons their respective icons

        :return: None
        """
        self.ui.btn_load.setIcon(Icon.get_icon("FOLDER_OPEN"))
        self.ui.btn_experiments.setIcon(Icon.get_icon("FLASK"))
        self.ui.btn_save.setIcon(Icon.get_icon("SAVE"))
        self.ui.btn_statistics.setIcon(Icon.get_icon("CHART_BAR"))
        self.ui.btn_settings.setIcon(Icon.get_icon("COGS"))
        self.ui.btn_modify.setIcon(Icon.get_icon("TOOLS"))
        self.ui.btn_analyse.setIcon(Icon.get_icon("HAT_WIZARD_BLUE"))
        self.ui.btn_analyse_all.setIcon(Icon.get_icon("HAT_WIZARD_RED"))
        self.ui.btn_delete_from_list.setIcon(Icon.get_icon("TIMES"))
        self.ui.btn_clear_list.setIcon(Icon.get_icon("TRASH_ALT"))
        self.ui.btn_reload.setIcon(Icon.get_icon("SYNC"))
        self.ui.btn_about.setIcon(Icon.get_icon("QUESTION"))

    def _connect_signals(self) -> None:
        """
        Method to connect the used signals

        Idempotent on purpose. Every line below is a bare connect(), so calling this twice would
        double-connect every slot and each queued update would be applied twice -- a duplicated
        table rebuild, two rows appended per emit, two status recomputations. There is only one
        caller today, so this is a guard against a future reconnect (on settings reload, or a window
        re-init) rather than a repair; it already cost real debugging time once, when a test double
        called this a second time.

        :return: None
        """
        if self._signals_connected:
            return
        self._signals_connected = True
        # Create signal for thread-safe gui updates
        self.prg_signal.connect(self._set_progress)
        self.selec_signal.connect(self._select_next_image)
        self.add_signal.connect(self.add_item_to_list)
        self.err_signal.connect(self._show_worker_error)
        self.enable_signal.connect(self._set_ui_enabled)
        self.table_signal.connect(self._apply_result_table)
        self.coloc_signal.connect(self._apply_coloc_pairs)
        self.ui.cmbx_coloc_pair.activated.connect(self._on_coloc_pair_chosen)
        self.row_signal.connect(self._append_result_row)
        self.status_signal.connect(self._apply_item_status)
        # The image list is lazy: rows revealed after the table was filled would carry no marker, so
        # it is re-applied whenever a page arrives. Cheap -- it walks only the revealed rows
        self.img_list_model.rowsInserted.connect(lambda *_: self._mark_displayed_images())
        # Connected exactly once, here. The parameters the slot needs live on the instance, so
        # save_results() does not have to (re-)connect a partial on every export
        self.check_timer.timeout.connect(self.check_for_running_threads)

    def _run_guarded(self, worker: Callable, *args) -> None:
        """
        Method to run a worker thread body, ensuring that errors are reported and that the ui is
        always re-enabled. Meant to be used as target of every thread started by this window

        :param worker: The method to execute in this thread
        :param args: The arguments to pass to the worker
        :return: None
        """
        try:
            worker(*args)
        except Exception:
            # sys.excepthook does not cover worker threads, so the error has to be routed to the
            # main thread manually
            self.err_signal.emit(worker.__name__, traceback.format_exc())
        finally:
            # An analysis that raised never reaches its own disarm, and a still-armed clamp would
            # silently hold every later progress bar at the value the failed run had reached
            self._prg_floor = None
            # Re-enable the ui via signal, since it must not be touched from this thread
            self.enable_signal.emit(True)

    def _show_worker_error(self, source: str, text: str) -> None:
        """
        Method to inform the user about an error which occured inside a worker thread. Connected to
        err_signal, thus always executed on the main thread

        :param source: The name of the worker the error originated from
        :param text: The formatted traceback of the error
        :return: None
        """
        LOGGER.error("Error during %s:\n%s", source, text)
        self.prg_signal.emit(f"Error during {source} -- Program ready", 100, 100, "")
        show_error_message(title="An error occured during execution",
                           info=f"An error occured at {time.strftime('%Y-%m-%d, %H:%M:%S')} "
                                f"during {source}",
                           text=f"During the execution of the program, following error occured:\n{text}")

    def _set_ui_enabled(self, state: bool) -> None:
        """
        Method to set the state of the buttons and the image list. Connected to enable_signal, thus
        always executed on the main thread

        :param state: The state to set the ui into
        :return: None
        """
        self.enable_buttons(state)
        self.ui.list_images.setEnabled(state)

    def _assert_main_thread(self, operation: str) -> None:
        """
        Method to verify that a ui operation is running on the GUI thread

        Touching a widget or a model from a worker thread does not fail immediately -- it corrupts
        Qt's internal state and surfaces later as an unreproducible freeze or crash. This turns
        that into a loud, deterministic failure at the point of the violation.

        The body lives in Util so the editor can use the same guard -- a dialog module cannot
        import this one to reach it, since that pulls TensorFlow in after PyQt5. The module flag is
        passed explicitly rather than read there, so setting STRICT_THREAD_AFFINITY on THIS module
        keeps taking effect

        :param operation: Name of the operation, used in the message
        :return: None
        :raises RuntimeError: If called off the GUI thread and strict checking is enabled
        """
        Util.assert_main_thread(operation, strict=STRICT_THREAD_AFFINITY, logger=LOGGER)

    def _apply_result_table(self, header: List[str], rows: List[List[str]]) -> None:
        """
        Method to fill the result table with rows prepared by a worker thread. Connected to
        table_signal, thus always executed on the main thread

        :param header: The column labels of the table
        :param rows: The prepared rows, as lists of cell texts
        :return: None
        """
        self._assert_main_thread("_apply_result_table")
        # Switching between the single-image and experiment views changes the column count, and Qt
        # drops the sort indicator to -1 when it does -- but the rows keep the order the now-defunct
        # sort produced, so the table showed neither that sort nor the natural one. Clearing the
        # sort explicitly when the header shape changes puts the rows back in the order they were
        # prepared in, which is the only order the table can honestly claim once the sort is gone.
        previous_header = []
        for i in range(self.res_table_model.columnCount()):
            # A column can exist without a header item, e.g. before the labels are first set
            header_item = self.res_table_model.horizontalHeaderItem(i)
            previous_header.append(header_item.text() if header_item else "")
        if previous_header != header:
            self.ui.table_results.sortByColumn(-1, Qt.AscendingOrder)
        self.res_table_model.setRowCount(0)
        self.create_table_rows(rows)
        # From the HEADER, and unconditionally. It used to be taken from the first row and only when
        # there was one -- so a fill with no rows kept the previous fill's width, and
        # setHorizontalHeaderLabels labels only as many columns as it is given and leaves any
        # surplus in place. The experiment view is one column wider than the single-image view, so
        # switching back to a rowless single-image fill left an unlabelled empty column behind.
        # setRowCount(0) does not reset the column count, and nothing else does
        self.res_table_model.setColumnCount(len(header))
        # Set header of table
        self.res_table_model.setHorizontalHeaderLabels(header)
        # Size the columns to what they now hold. Done here rather than by a ResizeToContents
        # resize mode so the cost is paid once per fill instead of on every data change, and so
        # the widths stay draggable afterwards
        self.ui.table_results.resizeColumnsToContents()
        # ...and then re-assert the stretch, because the call above just undid it.
        # resizeColumnsToContents assigns an explicit width to EVERY column, the last one included,
        # and Qt only recomputes the stretched section when a resize event arrives. So the table sat
        # narrower than its viewport until the window was resized -- reported from real use on
        # 2026-08-22, with minimise-and-restore as the workaround, which is precisely the resize
        # event it was waiting for. Measured on a 2600px window: 76px of unused width, 0 after this.
        #
        # The toggle is not redundant: the flag is already True, so setting it to True again is a
        # no-op. Turning it off and on is what forces the recomputation here rather than later
        result_header = self.ui.table_results.horizontalHeader()
        result_header.setStretchLastSection(False)
        result_header.setStretchLastSection(True)
        # setRowCount(0) above drops every span, so they are rebuilt for the rows just added
        self._update_result_table_spans()
        # Marked here rather than where _displayed_keys is set, because that runs on a worker
        # thread for the database-backed loads, and touching list items off the GUI thread is
        # not allowed
        self._mark_displayed_images()

    def _update_result_table_spans(self, *_) -> None:
        """
        Method to merge the result-table cells that repeat within one nucleus

        The table holds one row per channel per nucleus, so a nucleus with two focus channels
        occupies two rows and repeats all of its own values across both. Ten rows then read as ten
        nuclei when there are five. Merging the repeated cells makes the real count visible: five
        merged blocks are five nuclei.

        Which cells may be merged depends on how the rows are currently ordered, because merging is
        only honest while the rows it merges are adjacent:

        * ordered by a nucleus-level column, every nucleus keeps its rows together (they share the
          value and the sort is stable), so all nucleus-level columns merge across them;
        * ordered by a channel-level column, ``TableFilterModel.lessThan`` groups the rows into one
          block per channel, and each block holds exactly one row per nucleus -- nothing repeats
          except the channel itself, which is merged into a block heading instead.

        **The choice is made from the row order itself, never from the sort column.** Those two
        disagree whenever the header changes shape under an active sort: switching between the
        single-image and experiment views changes the column count, which leaves ``sortColumn()``
        at -1 while the rows keep the order the old sort gave them. Reading the sort column there
        selects nucleus merging for channel-grouped rows and silently merges nothing.

        Takes and ignores the arguments of ``sortIndicatorChanged``.

        :return: None
        """
        self._assert_main_thread("_update_result_table_spans")
        table = self.ui.table_results
        model = table.model()
        table.clearSpans()
        if model is None or not model.rowCount():
            return
        nucleus_runs = self._get_result_table_runs(model, NUCLEUS_KEY_COLUMN)
        if any(length > 1 for _, length in nucleus_runs):
            runs = nucleus_runs
            merged = [column for column in range(model.columnCount())
                      if model.column_name(column) not in CHANNEL_LEVEL_COLUMNS]
        else:
            # One row per nucleus per block: only the channel repeats, as a block heading
            runs = self._get_result_table_runs(model, "Channel")
            merged = [model.column_index("Channel")]
        # An order that groups by neither -- which a stale sort can produce -- merges nothing.
        # Spanning unrelated neighbours would state a grouping that is not there
        if not merged or merged[0] < 0:
            return
        # One repaint for the whole rebuild rather than one per setSpan
        table.setUpdatesEnabled(False)
        try:
            for start, length in runs:
                if length > 1:
                    for column in merged:
                        table.setSpan(start, column, length, 1)
        finally:
            table.setUpdatesEnabled(True)

    @staticmethod
    def _get_result_table_runs(model, column_name: str) -> List[Tuple[int, int]]:
        """
        Method to find the runs of consecutive rows sharing a value in the given column

        :param model: The result table's proxy model
        :param column_name: The header label of the column to group by
        :return: The runs, as (first row, number of rows). Empty if the table has no such column
        """
        column = model.column_index(column_name)
        if column < 0:
            return []
        values = [model.data(model.index(row, column), Qt.DisplayRole)
                  for row in range(model.rowCount())]
        runs = []
        start = 0
        for row in range(1, len(values) + 1):
            if row == len(values) or values[row] != values[start]:
                runs.append((start, row - start))
                start = row
        return runs

    def _append_result_row(self, cells: List[str]) -> None:
        """
        Method to append a single row to the result table. Connected to row_signal, thus always
        executed on the main thread

        QStandardItems belong to the thread of the model they are added to, so they are constructed
        here and not by the worker that produced the cell texts.

        :param cells: The text each cell of the row should contain
        :return: None
        """
        self._assert_main_thread("_append_result_row")
        items = []
        for cell in cells:
            item = QStandardItem(cell)
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            # The result table is a read-only view of the database. Rows built by this path used to
            # be left selectable and editable while create_table_row set neither, so a row was
            # editable in place while an analysis streamed it in and read-only once the image was
            # reselected. Any edit made in that window was silently discarded on the next rebuild,
            # since nothing writes the table back
            item.setSelectable(False)
            item.setEditable(False)
            # Derive the sort key once here, not on every comparison the sorting performs
            item.setData(create_sort_key(cell), SORT_ROLE)
            items.append(item)
        self.res_table_model.appendRow(items)
        self.ui.table_results.scrollToBottom()

    def _apply_item_status(self, all_items: bool) -> None:
        """
        Method to update the image list items after an analysis. Connected to status_signal, thus
        always executed on the main thread

        :param all_items: If true, every item of the list is checked, else only the selected one
        :return: None
        """
        self._assert_main_thread("_apply_item_status")
        if all_items:
            self.check_all_item_statuses()
        else:
            self.reflect_item_status_changes()

    def reload(self) -> None:
        """
        Method to reload the images folder

        :return: None
        """
        self.loaded_files = []
        self.add_images_from_folder(gpaths.images_path, reload=True)
        self.img_list_model.set_paths(self.loaded_files)
        self._forget_current_image()

    def fetch_more_images_if_needed(self, value: int, threshold: float = 0.75):
        """
        Method to check if more items need to be fetched

        :param value: The current value of the scroll bar
        :param threshold: The threshold used to determine, if more items should be fetched
        :return: None
        """
        max_ = self.ui.list_images.verticalScrollBar().maximum()
        if value > max_ * threshold:
            self.img_list_model.fetchMore(QModelIndex())

    def on_image_selection_change(self) -> None:
        """
        Will be called if a new image is selected

        :return: None
        """
        selected = self.ui.list_images.selectionModel().selectedIndexes()
        for index in selected:
            self.cur_img = self.img_list_model.get_item_at_index(index.row()).data()
        if not selected:
            # The list is ExtendedSelection, so Ctrl-clicking the selected row deselects it and
            # fires this handler with an empty selection. The loop above then does not run, and
            # without this cur_img kept pointing at the deselected image while btn_analyse stayed
            # enabled -- Analyse would have run against an image the user had just deselected.
            #
            # This does NOT cover clearing or reloading the list: those reset the model, and Qt
            # drops the selection on a model reset without emitting selectionChanged, so this
            # handler is never called for them.
            self.cur_img = None
        # Analysis needs a selected image, so the button follows that state. btn_analyse starts
        # disabled in the .ui, as btn_modify already did: before this, a freshly launched window
        # offered an enabled Analyse button with nothing loaded, and clicking it opened the settings
        # dialog before failing on cur_img
        self.ui.btn_analyse.setEnabled(self.cur_img is not None)
        if self.cur_img and self._suppress_table_reload:
            # A PROGRAMMATIC selection change -- the advance after an analysis, or the return to the
            # first image after a batch. cur_img and the buttons follow the new selection, because
            # the next Analyse must act on it, but the RESULT TABLE STAYS as it is: it still shows
            # the analysis that just finished, which is the thing the user actually wants to read.
            # Which image it belongs to is stated in lbl_exp_details and marked in the list, so the
            # table and the selection disagreeing is visible rather than silent.
            #
            # Before 2026-08-22 this branch did not exist, and the advance cleared the table through
            # the `else` below on every single-image analysis.
            self.enable_buttons(True, ana_buttons=True)
        elif self.cur_img:
            ana = self.cur_img["analysed"]
            if ana:
                # Get information for this image
                experiment = self.show_experiment_loading_warning_dialog()
                self.prg_signal.emit(f"Loading data from database for {self.cur_img['file_name']}",
                                     0, 100, "")
                self.load_saved_data(experiment)
            else:
                self.ui.lbl_status.setText("Program ready")
                self.res_table_model.setRowCount(0)
                # The table is now empty, so nothing is on display -- the marker and the label have
                # to go with it. Without this the previously shown image stayed bold in the list and
                # its name stayed above an empty table, which is the exact inconsistency the marker
                # exists to prevent
                self._displayed_keys = []
                self._mark_displayed_images()
                self.set_experiment_status_label_text("")
                self._apply_coloc_pairs([], None, False)
                self.enable_buttons(False, ana_buttons=False)
        else:
            self.ui.btn_analyse.setEnabled(False)

    def show_experiment_loading_warning_dialog(self) -> Union[str, None]:
        """
        Method to show the experiment loading warning dialog for the current image

        :return: The name of the associated experiment, if any. None if the image is not associated
        """
        # Get the associated experiment -- in ANY database since 2026-09-24, not only the active
        # one. An image in several experiments offers the first by name
        found = experiments.experiments_of_image(self.cur_img["key"])
        if not found:
            return
        exp = found[0]
        # Get number of attached images, from the experiment's own database
        req = experiments.requester_for(exp)
        try:
            num_imgs = len(req.get_associated_images_for_experiment(exp))
        finally:
            req.connector.close_connection()
        exit_code = self.open_two_choice_dialog(
            "Experiment attached!",
            "",
            f"The selected image is assigned to the experiment {exp}, "
            f"with {num_imgs} attached images. Loading it can take up"
            f" to approx. {num_imgs / 60:.2f} min ({num_imgs} secs). ",
            ("Load Experiment", "Load Image Data")
        )
        return exp if exit_code == QMessageBox.Ok else None

    @staticmethod
    def open_two_choice_dialog(title: str = "", info: str = "", text: str = "",
                               button_texts: Tuple[str, str] = ("", "")) -> int:
        """
        Method to open a two choice dialog

        :param title: The window title
        :param info: The info text
        :param text: The general text
        :param button_texts: The texts for the buttons
        :return: The exit code of the dialog
        """
        msg = QMessageBox()
        msg.setStyleSheet(Util.load_stylesheet("messagebox.css"))
        msg.setWindowIcon(Icon.get_icon("LOGO"))
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.setInformativeText(info)
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        msg.button(QMessageBox.Ok).setText(button_texts[0])
        msg.button(QMessageBox.Cancel).setText(button_texts[1])
        return msg.exec_()

    def load_saved_data(self, experiment: str = None) -> None:
        """
        Method to load saved data from the database

        The worker below reads self.cur_img, so it depends on the selection not changing while it
        runs. That is what disabling the list and the buttons here buys: the two paths that clear
        cur_img are the selection handler and clear/reload, and all of them are unreachable while
        the list is disabled. The invariant is stated because it is the only thing standing between
        _load_saved_data and a TypeError on a worker thread; a guard there would silently skip the
        load instead, which is worse than not having the problem.

        :param experiment: Name of the experimental data to load. None if only image data should be loaded
        :return: None
        """
        # Disable Buttons and list during loading -- see the note above, this is load-bearing
        self.enable_buttons(state=False)
        self.ui.list_images.setEnabled(False)
        load_thread = threading.Thread(target=self._run_guarded,
                                       args=(self._load_saved_data, experiment),
                                       daemon=True)
        load_thread.start()

    def _load_saved_data(self, experiment: str) -> None:
        """
        Private method to load the experiment data concurrently

        :param experiment: Name of the experiment
        :return: None
        """
        self.prg_signal.emit(f"Loading data from database for {self.cur_img['file_name']}, please wait...",
                             0, 100, "")
        # Load saved data from databank
        self.roi_cache = self.load_rois_from_database(self.cur_img["key"])
        self._roi_cache_img = self.cur_img
        # Create the result table from loaded data
        self.create_result_table(experiment)
        # Re-enable buttons and list. Runs on this worker thread, so it has to go through the
        # signal -- the two duplicated in-body enable calls this replaces did not
        self.enable_signal.emit(True)
        self.prg_signal.emit(f"Data loaded from database for {self.cur_img['file_name']}",
                             100, 100, "")

    def show_experiment_dialog(self) -> None:
        """
        Method to show the experiment dialog

        :return: None
        """
        # Create data for dialog
        data = {"keys": [], "paths": []}
        for path in self.loaded_files:
            data["keys"].append(ImageLoader.calculate_image_id(path))
            data["paths"].append(path)
        exp_dialog = ExperimentDialog(data=data)
        code = exp_dialog.exec()
        if code == QDialog.Accepted:
            try:
                exp_dialog.save_changes()
            except Exception as exc:                                 # noqa: BLE001
                LOGGER.exception("Saving the experiments failed")
                QMessageBox.warning(self, "Experiments not saved",
                                    f"The changes could not be saved completely:\n{exc}")
            # A migration takes images out of the standard database, so their analysed state in the
            # list may have changed
            self.check_all_item_statuses()

    def _show_loading_dialog(self) -> None:
        """
        Method to show a file loading dialog, which allows the user to select images.

        :return: None
        """
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        file_name, _ = QFileDialog.getOpenFileName(self, "Load images..", gpaths.images_path,
                                                   "Image Files (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)",
                                                   options=options)
        if file_name:
            self.add_item_to_list(file_name)

    def add_images_from_folder(self, url: str, reload: bool = False) -> None:
        """
        Method to load a whole folder of images

        :param url: The path of the folder
        :param reload: Indicator if a reload occurs
        :return: None
        """
        paths = []
        loaded_set = set(self.loaded_files)

        def images_in(folder: str) -> List[str]:
            """
            Every not-yet-loaded IMAGE file under `folder`

            Filtered by extension, because everything collected here is handed to
            add_images_to_database, which reads each file to get its metadata. A folder holding
            anything that is not an image -- and a user's image folder routinely does -- otherwise
            took the whole load down on the first non-image file it met.

            :param folder: The folder to walk
            :return: The image paths found, excluding those already loaded
            """
            found = []
            for walked_root, _dirs, walked_files in os.walk(folder):
                for name in walked_files:
                    full = os.path.join(walked_root, name)
                    if full in loaded_set:
                        continue
                    if os.path.splitext(name)[1].lower() in Util.IMAGE_FORMATS:
                        found.append(full)
            return found

        paths.extend(images_in(url))
        # If no images where found, open a file dialog to add images
        if not paths:
            files = str(QFileDialog.getExistingDirectory(self, "Select Directory to load images from"))
            paths.extend(images_in(files))
        self.loaded_files.extend(sorted(paths, key=lambda x: os.path.basename(x)))
        # Add new paths to database
        self.add_images_to_database(self.loaded_files)

    def add_images_to_database(self, images: List[str]) -> None:
        """
        Method to add the given list of images to the database

        :param images: List of image paths
        :return: None
        """
        for image in images:
            self.add_image_information_to_database(image)

    def add_image_information_to_database(self, path: str) -> None:
        """
        Method to add the information about the given image to the database

        :param path: The file path for this image
        :return: None
        """
        # Get md5 hash of this image
        md5 = ImageLoader.calculate_image_id(path)
        # Check if the image is already registered
        if self.requester.check_if_image_is_registered(md5):
            return
        # Get the required information
        d = ImageLoader.get_image_data(path)
        # Add the data to the database
        # Passed by keyword: the signature takes eleven same-looking values in a row, which is how
        # the minute slot silently received the day for as long as it did.
        #
        # NO RESOLUTION, since 2026-09-24. x_res/y_res hold the factor an ANALYSIS used, in pixels
        # per micrometre with `unit` naming it; the file's declaration is pixels per inch or
        # centimetre, and storing it in the same columns is what made the per-image scale dialog
        # offer 68493.72 px/um for demo.tif. The declaration is read from the file when it is
        # wanted -- see ask_for_per_image_scale
        self.inserter.add_new_image(md5,
                                    year=d["year"], month=d["month"], day=d["day"],
                                    hour=d["hour"], minute=d["minute"],
                                    channels=d["channels"], width=d["width"], height=d["height"])
        self.inserter.register_image_filename(path)
        self.connector.commit_changes()

    def add_item_to_list(self, path: str) -> None:
        """
        Utility method to add an image to the image list

        The model creates the list item itself, so only the path is needed here

        :param path: The path of the image to add
        :return: None
        """
        if not path:
            return
        # Let the model own the insertion, so it can emit the required Qt signals
        if not self.img_list_model.add_path(path):
            return
        self.loaded_files.append(path)
        self.add_image_information_to_database(path)

    def remove_image_from_list(self) -> None:
        """
        Method to remove a loaded image from the file list.

        :return: None
        """
        cur_ind = self.ui.list_images.currentIndex()
        # Without a selection currentIndex() is invalid (row -1), which would otherwise
        # resolve to the *last* image and delete the wrong entry
        if not cur_ind.isValid():
            return
        path = self.img_list_model.get_item_at_index(cur_ind.row()).data()["path"]
        if self.img_list_model.removeRow(cur_ind.row()):
            self.loaded_files.remove(path)

    def _forget_current_image(self) -> None:
        """
        Method to drop the current image and resync the controls that depend on one

        Must be called by anything that replaces the model's contents. Qt drops the selection on a
        model reset WITHOUT emitting selectionChanged, so on_image_selection_change never runs for
        those paths and neither cur_img nor btn_analyse would be updated -- leaving Analyse enabled
        for an image no longer in the list.

        Kept as one method rather than two copies so a future clearing path has a single thing to
        call. roi_cache is deliberately NOT touched here: it is dereferenced unguarded elsewhere,
        and which of those sites are reachable with no selection is a separate open question.

        :return: None
        """
        self.cur_img = None
        self.ui.btn_analyse.setEnabled(False)

    def clear_image_list(self) -> None:
        """
        Method to clear the list of loaded images

        :return: None
        """
        self.img_list_model.clear()
        self.loaded_files.clear()
        self._forget_current_image()

    def settings_for_analysis_dialog(self, batch: bool = False) -> Dict:
        """
        Method to build the settings the analysis dialog opens with

        **The main-channel nomination comes from the IMAGE when it has one.** RW, 2026-09-15:
        *"The analysis settings dialog should also show the correct main channel selection for
        images that were already analysed."* The dialog used to preselect `settings.main_channel`
        -- the program-wide default from the settings table -- every time it opened, because
        nothing writes a nomination back. So a user who analysed an image on Red met a dialog
        offering Blue the next time, and re-analysing without noticing produced an analysis on a
        channel they had not chosen.

        The per-image nomination is already recorded: `channels.main` is written at the end of
        every analysis, for whichever channel was used. This reads it back.

        **Not for a batch run.** "Analyse all" covers many images, which can carry different
        nominations, and one dialog cannot show several -- so the program-wide default is used
        there and nothing is guessed.

        **A COPY, never `self.settings` itself.** The dialog is handed a dict it reads freely and
        this method overwrites a key in it; writing that into the loaded program settings would
        make one image's nomination the default for every image afterwards, which is the opposite
        of what was asked for.

        :param batch: True when the run will cover every loaded image rather than the selected one
        :return: The settings for the dialog
        """
        settings = dict(self.settings)
        if batch or not self.cur_img:
            return settings
        # Columns are (md5, index_, name, active, main). An image that was never analysed has no
        # channel rows at all, and one analysed before the main flag was written has none set --
        # both leave the program-wide default in place rather than inventing a nomination
        channel_rows = self.requester.get_channels(self.cur_img["key"])
        # The co-localization pairs come back the same way, and for the same reason: re-analysing
        # an image should offer the comparison it was analysed with. Stored by channel NAME, so
        # they are mapped to indices through this image's own channel rows -- the program-wide
        # names may since have changed. A pair whose channel is gone is dropped rather than guessed
        index_of = {row[2]: row[1] for row in channel_rows}
        stored = self.requester.get_colocalization_pairs(self.cur_img["key"])
        pairs = [[index_of[a], index_of[b]] for a, b in stored if a in index_of and b in index_of]
        if pairs:
            settings["colocalization_pairs"] = pairs
        nominated = [row for row in channel_rows if row[4]]
        if not nominated:
            return settings
        settings["main_channel"] = nominated[0][1]
        LOGGER.debug("Analysis dialog opens on channel %s (%s), the nomination stored for %s",
                     nominated[0][1], nominated[0][2], self.cur_img["file_name"])
        return settings

    def show_analysis_settings_dialog(self, show_redo_option: bool = False) -> Optional[RunSettings]:
        """
        Method to show the analysis settings dialog

        :return: Bool which signifies if the dialog was confirmed or cancelled
        """
        anal_sett_dial = AnalysisSettingsDialog(
            settings=self.settings_for_analysis_dialog(batch=show_redo_option),
            all_=show_redo_option)
        code = anal_sett_dial.exec()
        if code == QDialog.Accepted:
            settings = anal_sett_dial.get_data()
            an_sett = settings["analysis_settings"]
            settings["analysis_settings"].update({x: y for (x, y) in self.settings.items() if x not in an_sett})
            # One factor for the run, or one per image. The checkbox lives in the settings dialog
            # but the IMAGE LIST does not -- this window knows which images the run covers, so the
            # second dialog is opened from here rather than from inside the first.
            if not settings.get("uniform_scale", True):
                per_image = self.ask_for_per_image_scale(
                    settings["analysis_settings"]["dots_per_micron"],
                    batch=show_redo_option)
                if per_image is None:
                    # Cancelled. Treated exactly like cancelling the settings dialog: an analysis
                    # that would run with the wrong scale is worse than one that does not run
                    self.ui.list_images.setEnabled(True)
                    self.enable_buttons(True)
                    return None
                settings["analysis_settings"]["per_image_scale"] = per_image
            return settings
        else:
            # If the dialog was rejected, abort analysis
            self.ui.list_images.setEnabled(True)
            self.enable_buttons(True)
            return None

    def ask_for_per_image_scale(self, default: float,
                                batch: bool = False) -> Union[Dict[str, float], None]:
        """
        Method to collect a conversion factor for every image of the coming run

        :param default: The factor from the analysis dialog, used to prefill every row
        :param batch: True when the run covers every loaded image rather than the selected one
        :return: The factor per image md5, or None if the user cancelled
        """
        paths = list(self.loaded_files) if batch else [self.cur_img["path"]]
        rows = []
        for path in paths:
            md5 = ImageLoader.calculate_image_id(path)
            # The value the FILE declares, offered as a suggestion and never applied on its own.
            # Read from the file and converted to px/um -- NOT from get_image_scale, which until
            # 2026-09-24 handed this dialog a raw px/inch value for an unanalysed image, and hands
            # it the previous run's factor for an analysed one, which no file declared
            declared = ImageLoader.declared_pixels_per_micron(path)
            rows.append((md5, os.path.basename(path), declared))
        dialog = ImageScaleDialog(rows, default=default, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return None
        return dialog.get_data()

    def analyze(self) -> None:
        """
        Method to analyze a loaded image

        :return: None
        """
        if not self.cur_img:
            self.selec_signal.emit(True)
        # The emit above selects the first image, but there may not be one -- an empty list leaves
        # cur_img as None. Checked before the settings dialog opens, so the user is not asked to
        # configure an analysis that cannot run. The button is also disabled in this state; this
        # guard is the safeguard for the two staying out of step
        if not self.cur_img:
            self.prg_signal.emit("No image selected -- load and select an image first",
                                 0, 100, "")
            return
        # Get settings for this analysis
        self.ui.list_images.setEnabled(False)
        self.enable_buttons(False)
        settings = self.show_analysis_settings_dialog()
        if not settings:
            # If the dialog was rejected, abort analysis
            return
        # Before anything starts: an image that belongs to experiments updates their databases too,
        # and RW ruled that the user is told how many first and can decline
        index, message = self.plan_experiment_updates([self.cur_img["key"]], settings)
        if message and not self.confirm_experiment_updates(message):
            self.ui.list_images.setEnabled(True)
            self.enable_buttons(True)
            self.prg_signal.emit("Analysis cancelled -- no database was changed", 0, 100, "")
            return
        self._run_index = index
        self.res_table_model.setRowCount(0)
        # The table is being emptied for a new run, so nothing is on display any more. Without this
        # the previous image would keep its marker and its name would stay above an empty table
        self._displayed_keys = []
        self._mark_displayed_images()
        self.set_experiment_status_label_text("")
        # ...and the pair selector, which describes the table and would otherwise outlive it
        self._apply_coloc_pairs([], None, False)
        self.prg_signal.emit(f"Analysing {self.cur_img['file_name']}",
                             0, 100, "")
        thread = Thread(target=self._run_guarded,
                        args=(self.analyze_image,
                              self.cur_img["path"],
                              "Analysis finished in {} -- Program ready",
                              100, 100, settings))
        thread.start()

    def analyze_image(self, path: str, message: str,
                      percent: Union[int, float],
                      maxi: Union[int, float],
                      analysis_settings: RunSettings) -> None:
        """
        Method to analyse the image given by path

        :param path: The path leading to the image
        :param message: The message to display above the progress bar
        :param percent: The value of the progress bar
        :param maxi: The maximum of the progress bar
        :param analysis_settings: The settings to apply to this analysis
        :return: None
        """
        self.enable_signal.emit(False)
        start = time.time()
        # Weights for the three stages that run here, after the Detector has returned. The Detector
        # gets the same table for the stages it owns, so the two halves cannot drift apart
        bounds = stage_bounds(analysis_settings["analysis_settings"]["method"])
        # Arm the monotonicity clamp for the duration of this analysis
        self._prg_floor = 0.0
        reporter = ProgressReporter(self._report_analysis_progress)
        reporter(0.0, "Starting analysis")
        # save_log follows the same "logging" setting the batch path honours, rather than being
        # hardcoded True -- otherwise the menu point would silence a batch run and not a single one
        data = self.detector.analyse_image(
            path, settings=analysis_settings,
            save_log=bool(analysis_settings["analysis_settings"].get("logging", True)),
            progress=reporter)
        self.report_plausibility(data)
        self.roi_cache = data["handler"]
        # Captured BEFORE the advance at the end of this method moves the selection off this image
        self._roi_cache_img = self.cur_img
        reporter.sub(*bounds[ELLIPSE])(0.0, "Calculating ellipse parameters")
        for roi in self.roi_cache:
            if roi.main:
                roi.calculate_ellipse_parameters()
        reporter.sub(*bounds[DATABASE])(0.0, "Writing results to database")
        self.save_rois_to_database(data, index=self._run_index)
        reporter.sub(*bounds[TABLE])(0.0, "Creating result table")
        self.create_result_table()
        # Only now is the analysis actually over. The previous version announced completion before
        # building the result table, so the bar read 100 % while work was still running
        self._prg_floor = None
        self.prg_signal.emit(message.format(f"{time.time() - start:.2f} secs"),
                             percent, maxi, "")
        self.enable_signal.emit(True)
        self.status_signal.emit(False)
        # Advance to the next image. Restored 2026-08-22 after the table was decoupled from the
        # selection -- see on_image_selection_change and _select_next_image.
        #
        # This emit was added 2026-08-15 and removed earlier on 2026-08-22, because advancing fired
        # on_image_selection_change, which cleared the result table this method had just built. The
        # analysis result was discarded on every single run and Romano reported it from real use.
        #
        # It works now because a PROGRAMMATIC selection change no longer replaces the table:
        # _select_next_image raises _suppress_table_reload while it moves the selection, so the
        # table keeps showing the analysis that just finished while the selection moves on to the
        # next image, ready for the next Analyse. Which image the table belongs to is stated in
        # lbl_exp_details and marked in the image list, so the two disagreeing is visible.
        #
        # Manual selection is untouched and still reloads -- that is Romano's rule, 2026-08-22:
        # "Selecting a new image from the list manually should still change the result table,
        # changing it automatically should retain the original result table."
        self.selec_signal.emit(False)

    def _report_analysis_progress(self, fraction: float, message: str) -> None:
        """
        Method to forward a progress fraction from the analysis onto the progress bar

        Called from the analysis thread by ProgressReporter, hence the signal rather than a direct
        widget call. Single-image analysis runs the Detector in-process, which is what allows a
        plain callback here; batch analysis runs it in a ProcessPoolExecutor, where Qt signals
        cannot cross the process boundary and an IPC queue would be needed instead.

        The bar is driven at PRG_RESOLUTION steps rather than 100 because `_set_progress` truncates
        the value to an int: at a maximum of 100 the sub-stage emits inside nucleus extraction would
        collapse onto the same handful of integers and the bar would still look frozen.

        :param fraction: Progress through the whole analysis, 0..1
        :param message: The text to show above the bar
        :return: None
        """
        self.prg_signal.emit(message, fraction * PRG_RESOLUTION, PRG_RESOLUTION, "")

    def analyze_all(self) -> None:
        """
        Method to perform concurrent batch analysis of registered images

        :return: None
        """
        self.enable_buttons(False)
        self.ui.list_images.setEnabled(False)
        # Get settings for this analysis
        settings = self.show_analysis_settings_dialog(show_redo_option=True)
        if not settings:
            return
        # The run's images are decided HERE, on the GUI thread, so the warning below can name how
        # many of them belong to experiments -- RW: "A solution has to be found for batch analysis.
        # Warning should be shown before the analysis starts, a declining should stop the
        # reanalysis." ONE warning for the whole run, not one per image
        paths = self.batch_candidates(settings)
        index, message = self.plan_experiment_updates(
            [ImageLoader.calculate_image_id(p) for p in paths], settings)
        if message and not self.confirm_experiment_updates(message):
            self.ui.list_images.setEnabled(True)
            self.enable_buttons(True)
            self.prg_signal.emit("Batch analysis cancelled -- no database was changed", 0, 100, "")
            return
        self._run_index = index
        thread = Thread(target=self._run_guarded, args=(self._analyze_all, settings, 10, paths))
        thread.start()

    def batch_candidates(self, settings: RunSettings) -> List[str]:
        """
        Method to decide which loaded images a batch run analyses

        One definition, used both to warn before the run and to run it. The rule is unchanged: an
        image is analysed unless it already was and "re-analyse" is off.

        :param settings: The settings the analysis dialog returned
        :return: The paths of the images to analyse
        """
        paths = []
        for image in self.loaded_files:
            md5 = ImageLoader.calculate_image_id(image)
            if not self.requester.check_if_image_was_analysed(md5) or settings["re-analyse"]:
                paths.append(image)
        return paths

    def plan_experiment_updates(self, md5s: List[str],
                                settings: RunSettings) -> Tuple[Dict[str, List[str]], Optional[str]]:
        """
        Method to work out which experiment databases a run will update, and what to tell the user

        RW, 2026-09-24: *"Re-Analysis should always update all experiment databases the image is
        part of [...] The user should be informed how many databases will be affected."* The
        standard database is always written and is not what the warning is about; the experiment
        databases are, because their stored results are replaced.

        :param md5s: The images the run will analyse
        :param settings: The settings the analysis dialog returned
        :return: The membership index to hand to the saves, and the warning to show -- None when no
            experiment database is affected
        """
        index = experiments.membership_index(md5s)
        per_database: Dict[str, int] = {}
        for md5 in md5s:
            for path in index.get(md5, []):
                per_database[path] = per_database.get(path, 0) + 1
        new_experiment = None
        if settings.get("add_to_experiment"):
            name = settings["experiment_details"]["name"]
            existing = experiments.database_of(name)
            if existing is None:
                new_experiment = name
            else:
                existing = os.path.abspath(existing)
                added = sum(1 for md5 in md5s if existing not in index.get(md5, []))
                if added:
                    per_database[existing] = per_database.get(existing, 0) + added
        if not per_database and not new_experiment:
            return index, None
        lines = [f"  - {os.path.basename(path)}: {count} image{'s' if count != 1 else ''}"
                 for path, count in sorted(per_database.items(),
                                           key=lambda item: os.path.basename(item[0]).lower())]
        affected = len(per_database) + (1 if new_experiment else 0)
        message = (f"This analysis will update {affected} experiment "
                   f"database{'s' if affected != 1 else ''} as well as the standard database.")
        if lines:
            message += ("\n\nThese images get the new results there, replacing any stored ones:\n"
                        + "\n".join(lines))
        if new_experiment:
            message += (f"\n\nA new database will be created for the experiment "
                        f"'{new_experiment}'.")
        return index, message

    def confirm_experiment_updates(self, message: str) -> bool:
        """
        Method to ask whether a run may update the experiment databases it affects

        Split out so the analysis can be driven without a modal window. No is the default: the
        action replaces stored results.

        :param message: The text from `plan_experiment_updates`
        :return: True to go ahead
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Update experiment databases?")
        box.setText(message)
        box.setInformativeText("Continue with the analysis?")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.No)
        return box.exec() == QMessageBox.Yes

    def _analyze_all(self, settings: RunSettings, batch_size: int = 10,
                     paths: Optional[List[str]] = None) -> None:
        """
        Method to perform concurrent batch analysis of registered images

        :param settings: The settings for this analysis, e.g. channel names, active channels ect.
        :param batch_size: The number of images that are loaded parallel
        :param paths: The images to analyse, as `analyze_all` decided them before warning about
            them; worked out here when not given
        :return: None
        """
        start_time = time.time()
        # Use a quarter of the available cores, but never less than 1
        workers = max(1, round(multiprocessing.cpu_count() * 0.25))
        # The initializer runs once per process: it silences logging there (the parent owns the log
        # file) and builds the single Detector that process analyses with
        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_init_worker) as e:
            # Clear the table and set its header on the GUI thread. The rows follow one by one via
            # row_signal as the results come in, so no rows are passed here
            self.table_signal.emit(["Image Name", "Image Hash", "Number of Nuclei",
                                    "Number of Foci", "Foci per Nucleus"], [])
            # The "logging" setting drives the message replay below. It used to be saved here,
            # overwritten with False and restored at the end -- a save/suppress/restore dance around
            # a flag that no module in core/ or gui/ ever read, so batch analysis neither silenced
            # nor emitted anything on account of it. Since the 2026-07-28 logging consolidation the
            # mechanism that exists is the replay: workers buffer their messages and the parent
            # writes them, which is what the menu point ("Activates console logging during
            # analysis") actually promises. .get with a default, as for quality_check: the settings
            # come from a user-editable JSON file and from callers that build the dict by hand
            log_analysis = settings["analysis_settings"].get("logging", True)
            self.prg_signal.emit("Starting multi image analysis", 0, 100, "")
            if paths is None:
                paths = self.batch_candidates(settings)
            LOGGER.info("Batch analysis of %d images", len(paths))
            maxi = len(paths)
            # Number of batches, rounded up -- the last one is short unless the count divides evenly
            total_batches = math.ceil(maxi / batch_size) if batch_size > 0 else 0
            # Counts images actually FINISHED, and the caption now reports this number directly.
            # It used to be displayed as `done + 1` -- the image being worked on -- under a label
            # reading "analysed", which is the off-by-one RW reported on 2026-09-13. The ETA is
            # measured over the same counter, and reusing one variable for the count and a 1-based
            # display is what made the ETA undercount by one and go negative on the final batch
            done = 0
            # Seeded so the per-batch log line below has values even if a batch yields nothing.
            # There is no `eta_text` any more: the ETA is not written into the caption at all since
            # 2026-09-20, it is emitted in `symbol` and counted down by the GUI thread. Until the
            # FIRST IMAGE finishes there is no estimate, and the countdown label stays empty --
            # only the "Starting multi image analysis" emit is ever shown in that state
            h = m = s = 0
            # Seconds of ANALYSIS reported by the workers, summed over finished images. The ETA is
            # derived from this rather than from wall-clock-over-count -- see where it is used
            work_done = 0.0
            # A plain slice loop. The previous start/stop/step arithmetic made the first batch
            # batch_size + 1 images long, and executed once even when there was nothing to analyse
            for batch_start in range(0, maxi, batch_size):
                s2 = time.time()
                tpaths = paths[batch_start:batch_start + batch_size]
                t_setts = [settings for _ in range(len(tpaths))]
                # save_log=False: the workers hand their messages back with the result instead of
                # appending to the log file themselves, so the entries stay in image order and
                # several processes never write the file at the same time
                t_savelog = [False for _ in range(len(tpaths))]
                # One tuple per image against a module-level function: the Detector stays in the
                # worker process instead of being pickled with every task
                res = e.map(_analyse_in_worker, zip(tpaths, t_setts, t_savelog))
                for r in res:
                    # Replay the log of the worker that analysed this image, if the user asked for
                    # analysis logging. The messages are discarded rather than buffered when off --
                    # they have already been produced, and holding them would only defer the cost
                    if log_analysis:
                        # console=False: the per-image block is ~30 lines, and a batch of eighty put
                        # ~2400 of them around this run's eight progress lines. The file still gets
                        # everything, in image order, which is the point of the replay
                        log_messages(r.get("log", ()), console=False)
                    # Outside the log_analysis branch above on purpose: the replayed record is
                    # file-only and optional, the verdict is neither
                    self.report_plausibility(r)
                    self.save_rois_to_database(r, all_=True, index=self._run_index)
                    # Get the image hash and file name
                    name = self.requester.get_image_filename(r["handler"].ident)
                    mnum = len([x for x in r["handler"] if x.main])
                    fnum = len([x for x in r["handler"] if not x.main])
                    fpn = ((fnum / mnum) if mnum > 0 else 0)
                    # Only the cell texts are produced here -- the QStandardItems are built by the
                    # slot, because model items belong to the thread of the model they enter
                    self.row_signal.emit([name, r["handler"].ident,
                                          str(mnum), str(fnum), f"{fpn:.2f}"])
                    done += 1
                    # .get, because a stubbed or older result may not carry it -- see the fallback
                    work_done += r.get("duration", 0.0) or 0.0
                    # PER IMAGE, not per batch (RW, 2026-09-13: "the ETA should be updated with
                    # every new image, it is of no real use if the ETA does not tick down during
                    # the batch"). This used to run once the batch had finished and was carried
                    # into the NEXT batch's caption, so at ten images a batch the figure stood
                    # still for ~75 s.
                    #
                    # WORK PER IMAGE DIVIDED BY THE WORKERS DOING IT -- not elapsed time divided by
                    # the count (RW, 2026-09-13: "the ETA starts really high and then only slowly
                    # decreases. The first image analysis time can be used to extrapolate").
                    # `elapsed / done` assumes images are processed one after another. They are not:
                    # `workers` run at once, so after the first completion the elapsed time already
                    # contains the pool's start-up AND the concurrent work of every image still in
                    # flight and not yet counted. Simulated against RW's own per-image timings --
                    # 22 images, 8 workers -- the old form showed 977 s against 74 s actually
                    # remaining, +1220 %, and then collapsed as the count caught up rather than as
                    # work completed. The form below showed +22 % on the same first image.
                    images_left = maxi - done
                    # No more parallelism is available than there is work left, so the tail of a run
                    # must not be divided by the full worker count
                    effective = min(workers, images_left) or 1
                    if work_done > 0:
                        # Not int(): truncating to whole seconds reports an ETA of zero for anything
                        # faster than a second per image
                        time_per_image = (work_done / done) / effective
                    else:
                        # Fallback for a result that carries no duration -- an older Detector, or a
                        # stand-in. Wrong in the way described above, but a wrong estimate beats
                        # none
                        time_per_image = (time.time() - start_time) / done if done else 0
                    eta = int(images_left * time_per_image)
                    h = eta // 3600
                    m = eta % 3600 // 60
                    s = eta % 3600 % 60
                    # h/m/s are for the LOG line below, which keeps the formatted figure because
                    # a log has no clock to tick. The caption no longer carries the ETA at all
                    # Emitted AFTER `done` is incremented, and reading `done` rather than
                    # `done + 1`. The emit used to sit at the top of this loop and show the image
                    # being WORKED ON under a label that says "analysed" -- so the first image of a
                    # run reported "analysed 1/22" with nothing yet finished, and the last reported
                    # the full count one image early (RW, 2026-09-13).
                    #
                    # The bar still counts BATCHES (RW, 2026-09-08), so its value does not move
                    # inside a batch while the caption does: the bar tracks whole units of work, the
                    # caption tracks what has actually been completed
                    self.prg_signal.emit(
                        f"Batch {batch_start // batch_size + 1}/{total_batches}"
                        f" -- analysed {done}/{maxi} images",
                        batch_start // batch_size, total_batches,
                        # The ETA travels in `symbol` rather than in the caption, so the GUI thread
                        # can count it down between images. See _set_progress for why this reuses an
                        # existing parameter instead of widening prg_signal
                        f"ETA:{eta}")
                cur_batch = batch_start // batch_size + 1
                msg = f"Analysed batch {cur_batch: 02d}/{total_batches: 02d} in {time.time() - s2: 09.3f} secs\t\t"\
                      f"Total: {time.time() - start_time: 09.3f} secs\t\t"\
                      f"ETA: {h:02d}h:{m:02d}m:{s:02d}s"
                LOGGER.info(msg)
            self.enable_signal.emit(True)
            # 100 / 100, not total_batches / total_batches: the loop emits the batch it is ABOUT to
            # run, so the last emit inside it reads total_batches - 1 and the bar would otherwise
            # stop one batch short of full
            self.prg_signal.emit("Analysis finished -- Program ready",
                                 100,
                                 100, "")
            self.selec_signal.emit(True)
            # Change the status of list items to reflect that they were analysed. The loop that
            # used to precede this set "analysed" on every item from this thread; it was redundant,
            # since check_all_item_statuses re-derives the flag from the database and overwrites it
            self.status_signal.emit(True)
        LOGGER.info("Total analysis time: %.3f secs", time.time() - start_time)

    @staticmethod
    def save_rois_to_database(data: Dict[str, Union[str, ROIHandler, np.ndarray, Dict[str, str]]],
                              all_: bool = False,
                              index: Optional[Dict[str, List[str]]] = None) -> List[str]:
        """
        Method to save an analysis result to every database it belongs in

        RW, 2026-09-24: an analysis is written to **the standard database and to every experiment
        database the image belongs to** -- *"Re-Analysis should always update all experiment
        databases the image is part of. This is the whole point of re-analyzing an image."* Until
        then it went to the ACTIVE database only. The active database is not a target of its own:
        when it is neither of those, it does not receive the result.

        An image analysed with "add to experiment" also goes to that experiment's database, which is
        CREATED if it does not exist yet -- *"Creating an experiment should create the database."*

        The rows are prepared ONCE -- the statistics are the expensive part -- and written to each
        database in its own transaction. A database that fails does not stop the others; the
        failures are raised together afterwards, so none is silent.

        :param data: The data dict returned by the Detector class
        :param all_: Deactivates printing to console
        :param index: The run's `experiments.membership_index`. Pass the one the pre-run warning was
            built from, so the databases written are exactly the ones the user was told about;
            built for this image when absent
        :return: The databases written to
        """
        key = data["id"]
        targets = experiments.analysis_targets(key, index)
        membership = None
        if data.get("add_to_experiment"):
            details = data["experiment_details"]
            path = experiments.database_of(details["name"])
            if path is None:
                path = experiments.create_experiment_database(details["name"], details["details"],
                                                              details["notes"])
                LOGGER.info("Created the database of experiment %s: %s", details["name"], path)
            membership = (os.path.abspath(path), details)
            if membership[0] not in targets:
                targets.append(membership[0])
        # data["channel_arrays"], not data["channels"]: the latter is the channel COUNT from the
        # image metadata and always was -- the analysis used to overwrite it here
        prepared = NucDetect.prepare_roihandler_for_database(data["handler"], data["channel_arrays"])
        failures = []
        for target in targets:
            try:
                NucDetect._write_result(target, data, prepared,
                                        membership[1] if membership and membership[0] == target
                                        else None)
            except Exception as exc:                                  # noqa: BLE001
                LOGGER.exception("Saving %s to %s failed", key, target)
                failures.append(f"{os.path.basename(target)}: {exc}")
        if failures:
            raise RuntimeError("The result could not be saved to every database -- "
                               + "; ".join(failures))
        if not all_:
            LOGGER.info("ROI saved to %d database(s)", len(targets))
        return targets

    @staticmethod
    def _write_result(target: str, data: Dict,
                      prepared: Tuple[List[Dict], List[Dict], List[Tuple]],
                      membership: Optional[Dict[str, str]]) -> None:
        """
        Method to write one analysis result into one database, in one transaction

        :param target: The database
        :param data: The data dict returned by the Detector class
        :param prepared: `prepare_roihandler_for_database`'s rows, computed once for all targets
        :param membership: The experiment details when the image is to be added to an experiment
            held in THIS database, else None
        :return: None
        """
        key = data["id"]
        connector = Connector(path=target)
        req = Requester(connector)
        ins = Inserter(connector)
        try:
            # A target that has never seen this image registers it first -- the standard database
            # when another one is active, since registration at load goes to the active database.
            # Without the images row every UPDATE below matches nothing and the result is lost.
            # A stubbed result without metadata cannot be registered and is written as before
            connector.create_tables()
            if not req.check_if_image_is_registered(key) and "width" in data:
                ins.add_new_image(key, year=data["year"], month=data["month"], day=data["day"],
                                  hour=data["hour"], minute=data["minute"],
                                  channels=data["channels"], width=data["width"],
                                  height=data["height"])
                if data.get("path"):
                    ins.register_image_filename(data["path"])
            # Clear any previously saved data for this image before writing the new results.
            #
            # This is unconditional on purpose. It used to be guarded by `get_info_for_image(key)[8]`
            # under a comment claiming to test whether the image had been analysed already -- but
            # index 8 is the image HEIGHT (analysed is 12), so the guard was true for every image
            # with a non-zero height and gated nothing. Testing `analysed` instead would have been a
            # REGRESSION, not a fix: delete_existing_image_data removes the roi, points and
            # statistics rows for this image and is a no-op when there are none, so deleting always
            # costs nothing on a first analysis -- while skipping it whenever `analysed` is 0 would
            # leave orphaned rows behind for an image whose earlier analysis was interrupted, and
            # the new results would be inserted alongside them.
            #
            # UNCONDITIONAL since 2026-09-16. The guard tested whether the image is REGISTERED,
            # and skipped the clearing when it is not -- but "no such image" is exactly the case
            # that needs it least safely: a second analysis of an unregistered image then wrote
            # its roi ALONGSIDE the first. Measured on 2026-09-15 by analysing demo.tif twice
            # through this path without registering it: 30 nuclei on Blue and 8 on Red in one
            # image, both sets of foci, and a result table of 76 rows mixing two analyses.
            #
            # Latent in the application, because add_image_information_to_database registers
            # every image at load -- but it cost an investigation, having produced a database
            # defect that does not exist in the running program.
            #
            # Deleting is free when there is nothing to delete: delete_existing_image_data issues
            # DELETEs keyed on this image and is a no-op for a hash with no rows, which is the
            # same argument the guard's own comment made for the first-analysis case.
            ins.delete_existing_image_data(key)
            # Added to the experiment in ITS OWN database only -- the standard database is to hold
            # no experiment data (RW, 2026-09-22)
            if membership:
                ins.add_image_to_experiment(key, membership["name"], membership["details"],
                                            membership["notes"], "Standard")
            # Update channel info. Cleared first: the rows are keyed by (md5, index) and were only
            # ever replaced, so re-registering an image with fewer channels than before left the
            # surplus indices in place -- and the editor offers exactly what this table says
            ins.remove_channels_for_image(key)
            for ind in range(len(data["names"])):
                ins.add_channel(key, ind, data["names"][ind],
                                data["active_channels"][ind], data["main_channel"] == ind)
            # Save scale and scale unit
            ins.set_image_scale(key, data["x_scale"], data["y_scale"])
            ins.set_image_scale_unit(key, data["scale_unit"])
            # Save data for detected ROI
            nuclei, foci, pdat = prepared
            # Check if there is any data to save
            if nuclei or foci:
                # Save data to database. This ALSO sets `analysed` as a side effect, which is what
                # the editor's own save path relies on; the explicit call below is what covers the
                # case where this branch is skipped
                ins.save_roi_data_for_image(key, nuclei, foci, pdat)
            # Per channel pair, and outside the `if` above on purpose: the pairs record what the
            # analysis was configured to compare even when it found nothing, which is what the
            # analysis dialog reads back for this image. .get, because a stubbed result or one
            # from before 2026-09-24 carries none
            ins.save_colocalization(key, data.get("colocalization_pairs", []),
                                    data.get("colocalization_distance", 0.0),
                                    data.get("colocalization", []))
            # Mark the image analysed WHETHER OR NOT anything was found.
            #
            # The flag used to be set only inside save_roi_data_for_image, above, so an analysis
            # that detected no nuclei left the image unmarked. The consequences were not obvious:
            # the result table would not reload on re-selection, and -- reported from real use on
            # 2026-08-22 -- **the manual editor could not be opened**, because it is gated on the
            # flag. So the one image a user most needs to correct by hand was the one they could
            # not open. "Analysed" means an analysis ran, not that it found something.
            ins.set_image_analysed(key)
            # Only commit once all writes succeeded, so a failed save doesn't persist a partial state
            connector.commit_changes()
        finally:
            # Always release the connection, even if an error interrupted the writes above --
            # closing without a commit rolls this database's writes back
            connector.close_connection()

    @staticmethod
    def prepare_roihandler_for_database(handler: ROIHandler, channels: List[np.ndarray]
                                        ) -> Tuple[List[Dict], List[Dict], List[Tuple]]:
        """
        Function to get the necessary data to save the given ROI to the database

        :param handler: The roi handler holding the ROI
        :param channels: List of the channels the roi are derived from
        :return: The nuclei and the foci, each as Inserter.save_roi_to_database takes them, and the
            ROI area data
        """
        nuclei = []
        foci = []
        pdat = []
        # Collect data
        for roi in handler.rois:
            dim = roi.calculate_dimensions()
            ellp = roi.calculate_ellipse_parameters()
            # Get the channel of the roi
            stats = roi.calculate_statistics(channels[handler.idents.index(roi.ident)])
            # match and co_localized are left out, and so stored as NULL: co-localization is stored
            # per channel pair in its own tables, and these two columns are read only for images
            # analysed before that -- see Requester.colocalization_cells
            row = {"hash": hash(roi), "image": handler.ident, "auto": True, "channel": roi.ident,
                   "center_x": str(dim["center_x"]), "center_y": str(dim["center_y"]),
                   "width": dim["width"], "height": dim["height"],
                   "detection_method": roi.detection_method, "area": stats["area"],
                   "intensity_average": stats["intensity average"],
                   "intensity_median": stats["intensity median"],
                   "intensity_maximum": stats["intensity maximum"],
                   "intensity_minimum": stats["intensity minimum"],
                   "intensity_std": stats["intensity std"],
                   "ellipse_center_x": ellp["center_x"], "ellipse_center_y": ellp["center_y"],
                   "ellipse_major": ellp["major_axis"], "ellipse_minor": ellp["minor_axis"],
                   "ellipse_angle": ellp["angle"]}
            if roi.main:
                row.update(eccentricity=ellp["eccentricity"], roundness=ellp["roundness"],
                           ellipse_area=ellp["area"], orientation_vector_x=ellp["orientation_y"],
                           orientation_vector_y=ellp["orientation_x"],
                           ellipticity=ellp["shape_match"])
                nuclei.append(row)
            else:
                row["associated"] = hash(roi.associated) if roi.associated else None
                foci.append(row)
            for p in roi.area:
                pdat.append((hash(roi), p[0], p[1], p[2]))
        return nuclei, foci, pdat

    def load_rois_from_database(self, md5: str) -> ROIHandler:
        """
        Method to load all rois associated with this image

        :param md5: The md5 hash of the image
        :return: A ROIHandler containing all roi
        """
        self.prg_signal.emit(f"Loading data",
                             0, 100, "")
        # Get requester
        # main comes from the channels table a few lines below, which records the nomination
        # made when the image was analysed
        rois = ROIHandler(ident=md5)
        entries = self.requester.get_associated_roi(md5)
        names = self.requester.get_channels(md5)
        for name in names:
            rois.idents.insert(name[1], name[2])
            # `main` from the channels table, not only from the roi. `ROIHandler.add_roi` is the
            # only other thing that sets it, so an image whose analysis found NOTHING arrived at
            # the editor with main="" -- and saving then raised `ValueError: '' is not in list`.
            # The channels table records which channel was nominated whether or not anything was
            # found in it, which is exactly the fact that was missing. Columns are
            # (md5, index_, name, active, main)
            if name[4]:
                rois.main = name[2]
        processed_roi = self.process_roi_database_entries(entries)
        rois.add_rois(processed_roi)
        # Named from the md5 this method was asked for, not from cur_img: the two are the same image
        # on every current call path, but reaching for the window's selection to label data fetched
        # by hash is a coupling this method does not need -- and it was the only thing here that
        # could fail when nothing is selected
        LOGGER.info("Loaded %d roi of image %s from database", len(rois),
                    self.hash_to_name.get(md5, md5))
        return rois

    def process_roi_database_entries(self, entries: List[StoredROI]) -> List[ROI]:
        """
        Method to process the stored ROI
        :param entries: The entries to convert
        :return: List of created ROI objects
        """
        main_ = []
        sec = []
        statkeys = ("area", "intensity average", "intensity median", "intensity maximum",
                    "intensity minimum", "intensity std", "eccentricity", "roundness")
        ellkeys = ("center_x", "center_y", "major_axis", "minor_axis", "angle", "orientation_x",
                   "orientation_y", "area", "shape_match")
        ind = 1
        max_ = len(entries)
        roi = []
        for entry in entries:
            self.prg_signal.emit(f"Loading ROI:  {ind}/{max_}",
                                 ind, max_, "")
            # is_nucleus, which is the table the row came from -- not a missing association, which a
            # focus outside every nucleus has as well
            temproi = ROI(channel=entry.channel, main=entry.is_nucleus, auto=bool(entry.auto),
                          associated=entry.associated, method=entry.detection_method)
            stats = self.requester.get_statistics_for_roi(entry.hash, entry.image)
            # None means the roi was stored without measurements. It used to be an empty tuple, which sliced
            # to another empty tuple and produced {} without anyone noticing; the ROI is still
            # usable -- its area comes from the points table below -- so the empty dict is kept as
            # the behaviour, just written down
            temproi.stats = dict(zip(statkeys, stats[2:10])) if stats else {}
            if temproi.main:
                main_.append(temproi)
            else:
                sec.append(temproi)
            rle = []
            for p in self.requester.get_points_for_roi(entry.hash):
                rle.append((p[1], p[2], p[3]))
            temproi.set_area(rle)
            # extract_statistics_for_roi indexes statistics[10:18] for a main roi, so a
            # roi without measurements cannot produce ellipse parameters either
            ellp = self.extract_statistics_for_roi(stats, temproi.main and stats is not None)
            temproi.ell_params = dict(zip(ellkeys, ellp))
            temproi.id = entry.hash
            ind += 1
            roi.append(temproi)
        for m in main_:
            for s in sec:
                if s.associated == hash(m):
                    s.associated = m
        return roi

    @staticmethod
    def extract_statistics_for_roi(statistics: Tuple, is_main: bool = False) -> Tuple:
        """
        Method to extract the statistics from database results

        :param statistics: The statistics to extract
        :param is_main: Is the roi a main roi?
        :return: The extracted statistics
        """
        if not is_main:
            return None, None, None, None, None, None, None, None, None
        center_x = statistics[10]
        center_y = statistics[11]
        major = statistics[12]
        minor = statistics[13]
        angle = statistics[14]
        area = statistics[15]
        ov_x = statistics[16]
        ov_y = statistics[17]
        ellip = statistics[18]
        return center_x, center_y, major, minor, angle, area, ov_x, ov_y, ellip

    def create_result_table(self, experiment: str = None, image_key: str = None) -> None:
        """
        Method to create the result table

        Named create_result_table_from_list until 2026-08-15, and it took a ROIHandler it never
        read. The rows come from prepare_main_table_rows, which queries the DATABASE; nothing here
        has ever consulted an in-memory ROI list. The database is correctly authoritative -- every
        writer commits before the table is rebuilt, analysis through save_rois_to_database and
        manual edits through EditorView.apply_all_changes, and the handler does not carry the
        association and modification bookkeeping the latter writes. So anything wanting to render a
        specific in-memory ROI set has to go through the database, which the old signature hid.

        Safe to call from a worker thread: the database queries stay on the calling thread and only
        the finished rows are handed to the GUI thread via table_signal. Emitting from the GUI
        thread itself keeps the old synchronous behaviour, since Qt connects a same-thread emit
        directly.

        :param experiment: The experiment to load
        :param image_key: The image to show when no experiment is, if not the selected one
        :return: None
        """
        self.prg_signal.emit(f"Create Result Table",
                             0, 100, "")
        # Create header
        header = copy(NucDetect.STANDARD_TABLE_HEADER)
        if experiment:
            header.insert(2, "Group")
        # The pairs offered are those the SHOWN images compared, so they are collected before the
        # rows are built. A pair chosen for a previous view that none of these images compared
        # falls back to each image's first pair rather than filling the column with n/a
        # AN EXPERIMENT IS READ FROM ITS OWN DATABASE, whichever one is active -- RW, 2026-09-24:
        # the views "should read accross databases". A single image is read from the active one
        req = experiments.requester_for(experiment) if experiment else self.requester
        try:
            if experiment:
                keys = list(req.get_associated_images_for_experiment(experiment))
            else:
                key = image_key or (self.cur_img["key"] if self.cur_img else None)
                keys = [key] if key else []
            pairs = self.collect_colocalization_pairs(keys, req)
            pair = self._coloc_pair if self._coloc_pair in pairs else None
            self._table_experiment = experiment
            rows = self.prepare_main_table_rows(experiment, pair=pair, image_key=image_key,
                                                req=req)
        finally:
            if req is not self.requester:
                req.connector.close_connection()
        self.coloc_signal.emit([list(x) for x in pairs], list(pair) if pair else None,
                               bool(experiment))
        self.table_signal.emit(header, rows)

    def collect_colocalization_pairs(self, keys: List[str],
                                     req: Optional[Requester] = None) -> List[Tuple[str, str]]:
        """
        Method to collect every channel pair the given images were analysed with

        :param keys: The md5 hashes of the images
        :param req: The database to read; the active one when not given
        :return: The pairs, sorted and without repetition
        """
        req = req or self.requester
        pairs = set()
        for key in keys:
            pairs.update(req.get_colocalization_pairs(key))
        return sorted(pairs)

    def _apply_coloc_pairs(self, pairs: List[List[str]], selected: Optional[List[str]],
                           several: bool) -> None:
        """
        Method to offer the displayed images' channel pairs in cmbx_coloc_pair. Connected to
        coloc_signal, thus always executed on the main thread

        **Hidden when there is nothing to choose** -- no pair at all, which is every image analysed
        before pairs existed and every image with a single foci channel. RW asked for the ETA
        label to take space only when it showed something, and the same holds here.

        An experiment gets one extra entry, first: each image's own first pair. That is not the
        same as any single pair once the images differ, and it is the only choice under which an
        image analysed before pairs existed shows its stored value -- see
        Requester.colocalization_cells. A single image has no use for it: its first pair IS the
        first entry.

        :param pairs: The pairs, as [channel_a, channel_b]
        :param selected: The pair the table was built with, or None for each image's first pair
        :param several: True when the table shows an experiment rather than one image
        :return: None
        """
        self._assert_main_thread("_apply_coloc_pairs")
        combo = self.ui.cmbx_coloc_pair
        combo.blockSignals(True)
        try:
            combo.clear()
            if several:
                combo.addItem("Each image's first pair", None)
            for a, b in pairs:
                combo.addItem(f"{a} / {b}", (a, b))
            index = combo.findData(tuple(selected)) if selected else 0
            combo.setCurrentIndex(max(0, index))
        finally:
            combo.blockSignals(False)
        visible = bool(pairs)
        combo.setVisible(visible)
        self.ui.lbl_coloc_pair.setVisible(visible)

    def _on_coloc_pair_chosen(self, index: int) -> None:
        """
        Method to rebuild the result table for the pair chosen in cmbx_coloc_pair

        Rebuilds the view that is ON SCREEN, which is not necessarily the selected image: after an
        analysis the selection advances while the table keeps showing the image just analysed.

        :param index: The chosen entry
        :return: None
        """
        data = self.ui.cmbx_coloc_pair.itemData(index)
        self._coloc_pair = tuple(data) if data else None
        experiment = self._table_experiment
        if not experiment and not self._displayed_keys:
            return
        image_key = None if experiment else self._displayed_keys[0]
        threading.Thread(target=self._run_guarded,
                         args=(self.create_result_table, experiment, image_key),
                         daemon=True).start()

    def prepare_main_table_rows(self, experiment: Union[str, None] = None,
                                pair: Optional[Tuple[str, str]] = None,
                                image_key: Optional[str] = None,
                                req: Optional[Requester] = None) -> List[List[str]]:
        """
        Method to prepare the rows of the result table on the main UI

        :param experiment: Name of the experiment to show. None if only the current image should be shown
        :param pair: The channel pair for the Co-Loc. column; None for each image's first pair
        :param image_key: The image to show when no experiment is, if not the selected one -- a
            pair change rebuilds whatever is on screen, which after an analysis is not the selection
        :param req: The database to read -- the experiment's own for an experiment; the active one
            when not given
        :return: The prepared rows
        """
        req = req or self.requester
        # The label and the list marker both answer "what am I looking at?", which stopped being
        # obvious on 2026-08-22: an automatic advance moves the SELECTION without changing the
        # table, so the two can legitimately disagree. Naming the source here is what makes that
        # visible instead of silent -- Romano asked for the names, not just the counts
        if experiment:
            # Get all assigned images
            num_imgs = req.get_number_of_associated_images_for_experiment(experiment)
            # Load data for experiment
            rows = self.get_table_data_from_database(experiment, pair, req)
            # Sort rows according to group
            rows = sorted(rows, key=lambda x: x[1])
            self.set_experiment_status_label_text(
                f"Showing experiment: {experiment}\nImages: {num_imgs}"
            )
            self.cur_exp = experiment
            # Every image of the experiment is on screen, so every one of them is marked
            self._displayed_keys = list(req.get_associated_images_for_experiment(experiment))
        else:
            key = image_key or self.cur_img["key"]
            name = (self.cur_img["file_name"] if self.cur_img and key == self.cur_img["key"]
                    else self.requester.get_image_filename(key))
            rows = self.get_table_data_for_image(key, pair)
            self.set_experiment_status_label_text(
                f"Showing image: {name}\nExperiment: None"
            )
            self._displayed_keys = [key]
        return rows

    def create_table_rows(self, rows: List[List[str]], append: bool = True) -> Union[None, List[List[QStandardItem]]]:
        """
        Method to create multiple table rows

        :param rows: The rows to create
        :param append: If true, the row will be directly appended to the results table
        :return: None if append, else the created row
        """
        item_rows = []
        for row in rows:
            item_rows.append(self.create_table_row(row, append))
        if not append:
            return item_rows

    def create_table_row(self, cells: List[str], append: bool = True) -> Union[None, List[QStandardItem]]:
        """
        Method to create a table row

        :param cells: The text each cell of the row should contain
        :param append: If true, the row will be directly appended to the results table
        :return: None if append, else the created row
        """
        # Iterate over created rows
        item_row = []
        # Create an QStandardItem for each cell in the row
        for cell in cells:
            item = QStandardItem()
            item.setText(cell)
            item.setTextAlignment(QtCore.Qt.AlignCenter)
            item.setSelectable(False)
            item.setEditable(False)
            # Derive the sort key once here, not on every comparison the sorting performs
            item.setData(create_sort_key(cell), SORT_ROLE)
            item_row.append(item)
        if append:
            # Append the item row to the table model
            self.res_table_model.appendRow(item_row)
            return
        return item_row

    def get_table_data_from_database(self, experiment: str,
                                     pair: Optional[Tuple[str, str]] = None,
                                     req: Optional[Requester] = None) -> List[List[str]]:
        """
        Method to load the data of an experiment from the database

        :param experiment: The name of the experiment to get the data for
        :param pair: The channel pair for the Co-Loc. column; None for each image's first pair
        :param req: The experiment's database; the active one when not given
        :return: List of row to created for display
        """
        req = req or self.requester
        # Get images associated with experiment
        imgs = req.get_associated_images_for_experiment(experiment)
        rows: List[List[str]] = []
        # Iterate over all images
        for img in imgs:
            # Check if the image is already analysed
            if not req.check_if_image_was_analysed(img):
                continue
            row = self.get_table_data_for_image(img, pair, req)
            # Check if the image was assigned to a group
            group = req.get_associated_group_for_image(img, experiment)
            for row_ in row:
                row_.insert(2, group)
            rows.extend(row)
        return rows

    @staticmethod
    def report_plausibility(result: Dict) -> None:
        """
        Method to raise the detector's plausibility verdict for one analysed image

        The Detector cannot do this itself. In a batch run it executes in a ProcessPoolExecutor
        worker, whose logger is a NullHandler by design, so anything it logs directly is dropped --
        it therefore reports the figures into its own buffered analysis log and hands the verdict
        back with the result. This is the parent side of that: it runs for single and batch
        analyses alike, and it is NOT gated on the "logging" setting, because that setting governs
        the per-image analysis record and this is a warning about the result itself.

        :param result: One analysis result, as returned by Detector.analyse_image
        :return: None
        """
        # .get, because a stubbed result or one produced before 2026-09-15 carries no verdict
        plausibility = result.get("plausibility")
        if not plausibility or not plausibility.get("implausible"):
            return
        LOGGER.warning("Implausible detection result for %s: %s -- %d nuclei, %d below and %d "
                       "above the size bounds, %d touching the image border",
                       result.get("id", "unknown image"),
                       plausibility.get("reason", "see the analysis log"),
                       plausibility["nuclei"], plausibility["below_min_area"],
                       plausibility["above_max_area"], plausibility["border"])

    def get_table_data_for_image(self, img: str,
                                 pair: Optional[Tuple[str, str]] = None,
                                 req: Optional[Requester] = None) -> List[List[str]]:
        """
        Method to get the table data for the specified image

        :param img: The md5 hash of the image to get the data for
        :param pair: The channel pair for the Co-Loc. column; None for the image's first pair
        :param req: The database to read; the active one when not given
        :return: List of rows created for display
        """
        req = req or self.requester
        # Convert key to file name
        name = req.get_image_filename(img)
        self.prg_signal.emit(f"Creating result table for image {name}", 0, 100, "")
        rows = req.get_table_data_for_image(img, name, pair)
        self.prg_signal.emit(f"Creating result table for image {name}", 100, 100, "")
        return rows

    def set_experiment_status_label_text(self, status: str) -> None:
        """
        Method to display information about experiment details on screen

        :param status: The details to display
        :return: None
        """
        self.ui.lbl_exp_details.setText(status)

    def _mark_displayed_images(self) -> None:
        """
        Method to mark, in the image list, the image(s) the result table currently shows

        **Necessary because the table and the selection can now disagree.** An automatic advance
        moves the selection without changing the table, so without a marker the user would have no
        way to tell which image the numbers on screen belong to. Romano asked for this together with
        the label above the table, and the two answer the same question in two places.

        **Bold plus a foreground colour, not a background one.** The background already carries the
        analysed/modified state (`Color.ITEM_ANALYSED` / `ITEM_MODIFIED`), and those are orthogonal
        to "is being shown" -- an image can be any combination of the three. Reusing the background
        would have made one state hide another.

        Only REVEALED rows can be marked, because the model is lazy and unrevealed rows have no
        item yet. That is why this is also connected to the model's rowsInserted.

        :return: None
        """
        self._assert_main_thread("_mark_displayed_images")
        shown = set(self._displayed_keys)
        for row in range(self.img_list_model.rowCount()):
            item = self.img_list_model.get_item_at_index(row)
            if item is None:
                continue
            data = item.data()
            font = item.font()
            is_shown = bool(data) and data.get("key") in shown
            font.setBold(is_shown)
            item.setFont(font)
            # QStandardItem has no "clear the foreground" call, so the unmarked state is an explicit
            # default brush rather than an omission
            item.setForeground(Color.ITEM_DISPLAYED if is_shown else Color.ITEM_DEFAULT_TEXT)

    def enable_buttons(self, state: bool = True, ana_buttons: bool = True) -> None:
        """
        Method to disable or enable the GUI buttons

        :param state: The state the buttons will set into
        :param ana_buttons: Indicates if the status of the analysis buttons also should be changed
        :return: None
        """
        self._assert_main_thread("enable_buttons")
        if ana_buttons:
            self.ui.btn_analyse.setEnabled(state)
            self.ui.btn_analyse_all.setEnabled(state)
            self.ui.btn_clear_list.setEnabled(state)
            self.ui.btn_delete_from_list.setEnabled(state)
            self.ui.btn_reload.setEnabled(state)
        self.ui.btn_load.setEnabled(state)
        self.ui.btn_save.setEnabled(state)
        self.ui.btn_statistics.setEnabled(state)
        self.ui.btn_modify.setEnabled(state)

    def _select_next_image(self, first: bool = False) -> None:
        """
        Method to select the next image in the list of loaded images. Selects the first image if no
        image is selected

        STOPS AT THE LAST IMAGE rather than wrapping round to the first. In a batch run wrapping
        re-selects an already-analysed image, which reads as though the run started over. The
        pre-2026-08-15 code wrapped, but only because that was the behaviour it had always had.

        :param first: Select the first image rather than advancing. Used when nothing is selected
                      yet and when a batch run finishes
        :return: None
        """
        model = self.img_list_model
        cur_ind = self.ui.list_images.currentIndex()
        # An empty list has nothing to select, and index(0, 0) would be invalid.
        #
        # rowCount() counts REVEALED items, so a model that has paths but has not been asked for a
        # page yet reports 0 and this returns. That is deliberate: fetching a page here to make
        # first=True "work" was tried on 2026-08-15 and reverted, because analyze() emits
        # selec_signal(True) when nothing is selected, and revealing a row there let it pick an
        # image on the user's behalf and open the settings dialog -- defeating the guard that
        # Analyse with no selection must abort rather than choose. In the running application the
        # view is visible and Qt fetches the first page itself, so nothing is lost by returning.
        if not model.rowCount():
            return
        if first or not cur_ind.isValid():
            row = 0
        else:
            # rowCount() counts REVEALED items -- it returns the lazy-loading cursor, not
            # len(self._paths) -- so being on the last row does not mean being on the last image.
            # Reveal the next page before deciding, or advancing would stop at the first page
            # boundary and look like the end of the list
            if cur_ind.row() >= model.rowCount() - 1 and model.canFetchMore(QModelIndex()):
                model.fetchMore(QModelIndex())
            # rowCount() is a count, currentIndex().row() an index. Comparing them directly asked
            # the model for index(rowCount, 0) while on the last row -- one past the end. Qt does
            # not raise for that, it returns an invalid index, and select()/setCurrentIndex() read
            # an invalid index as "no item", so the selection was silently cleared
            if cur_ind.row() >= model.rowCount() - 1:
                return
            row = cur_ind.row() + 1
        nex = model.index(row, 0)
        # EVERY selection change made from here is programmatic, so none of them may replace the
        # result table -- that is the whole difference between "the user picked an image" and "the
        # program moved on". The flag is read by on_image_selection_change, which Qt delivers
        # synchronously for a same-thread selection change, so the try/finally covers it exactly.
        #
        # This also protects the BATCH summary table: the emit at the end of a batch run selects the
        # first image, which used to reload that image's data over the summary the run had just
        # produced. Same defect as the single-image one, one layer along.
        self._suppress_table_reload = True
        try:
            self.ui.list_images.selectionModel().select(nex, QItemSelectionModel.Select)
            self.ui.list_images.setCurrentIndex(nex)
        finally:
            self._suppress_table_reload = False

    def _set_progress(self, text: str, progress: Union[int, float], maxi: Union[int, float], symbol: str) -> None:
        """
        Method to control the progress bar. Should not be called directly, emit the progress signal instead

        While an analysis is running the bar is held monotonic: `_prg_floor` is armed by
        analyze_image and the value is never allowed to fall below the highest one already shown.
        The stage weights driving it are measured, but measured on one image on one machine, and
        stage shares move with nucleus and foci count -- so the estimate *will* be wrong on some
        images. The clamp is what makes a wrong estimate degrade into "the bar pauses" rather than
        "the bar goes backwards", which is what users actually reported.

        The clamp is opt-in rather than global because this method also serves loading, export and
        ROI progress, which legitimately restart at low values without passing through zero.

        **`symbol` also carries the ETA**, in the form `ETA:<seconds>`. That is a reuse of an
        existing parameter rather than a widening of `prg_signal`, at RW's instruction
        (2026-09-20): the signal is `(str, float, float, str)` and serves loading, export and ROI
        progress as well as analysis, so adding a field would touch every one of its 22 emitters
        for the benefit of one. `symbol` was passed `""` by all of them, so it was free.

        An `ETA:` symbol seeds the countdown and is NOT appended to the caption -- the countdown
        owns that number now, and shows it inside the bar. **Anything else is appended exactly as before**, and an empty symbol
        CLEARS the countdown, which is what ends it: every non-analysis emitter passes `""`, and so
        does the "Analysis finished" emit.

        :param text: The text to show above the bar
        :param progress: The value of the bar
        :param maxi: The max value of the bar
        :param symbol: `ETA:<seconds>` to drive the countdown, `""` to clear it, or a symbol to
            print after the displayed values
        :return: None
        """
        if self._prg_floor is not None:
            progress = max(progress, self._prg_floor * maxi)
            self._prg_floor = progress / maxi if maxi else 0.0
        if symbol.startswith("ETA:"):
            self._set_eta(symbol[4:])
            symbol = ""
        elif not symbol:
            self._set_eta(None)
        self.ui.lbl_status.setText(f"{text} -- {(progress / maxi) * 100:.2f}% {symbol}")
        self.ui.prg_bar.setMaximum(int(maxi))
        self.ui.prg_bar.setValue(int(progress))

    def _set_eta(self, seconds: Union[str, float, None]) -> None:
        """
        Method to arm, re-arm or clear the ETA countdown

        The countdown is the progress bar's own text, not a widget beside it. A label was tried
        first, on 2026-09-20, and removed the next day: a QLabel sharing a row with the bar takes
        its width off the bar for as long as it exists, and an empty one still occupies its
        minimumWidth, so the bar was 116 px short while idle and 201 px short mid-run.

        :param seconds: Seconds remaining, or None to clear the countdown
        :return: None
        """
        self._assert_main_thread("_set_eta")
        if seconds is None:
            self._eta_deadline = None
            self.eta_timer.stop()
            self.ui.prg_bar.setFormat(PROGRESS_FORMAT)
            return
        try:
            remaining = float(seconds)
        except (TypeError, ValueError):
            # A malformed ETA must not take down the analysis it is describing -- the same rule the
            # focus-detection log line was rewritten under on 2026-09-13
            LOGGER.warning("Unreadable ETA %r -- countdown cleared", seconds)
            self._set_eta(None)
            return
        self._eta_deadline = time.time() + max(remaining, 0)
        # Painted immediately rather than waiting up to a second for the first tick, which is what
        # makes the display JUMP when a new estimate arrives instead of drifting to it
        self._tick_eta()
        if not self.eta_timer.isActive():
            self.eta_timer.start()

    def _tick_eta(self) -> None:
        """
        Method to repaint the ETA countdown, called once a second while an analysis is running

        Writes ``prg_bar``'s format rather than a label's text. setFormat is cheap and the bar
        repaints itself; there is no separate widget to keep in step.

        :return: None
        """
        if self._eta_deadline is None:
            self.eta_timer.stop()
            return
        # CEIL, not int(). The deadline is set from `now + seconds`, so by the time this runs even
        # a few microseconds later the difference is already just under the whole number -- an ETA
        # of 125 s painted as 124 immediately, losing a second before the clock had moved. Ceiling
        # also gives a countdown the right end: it reads 1 while any time at all remains and
        # reaches 0 exactly at the deadline. Caught by a test, not by reading the code
        remaining = math.ceil(max(self._eta_deadline - time.time(), 0))
        self.ui.prg_bar.setFormat(ETA_FORMAT.format(hours=remaining // 3600,
                                                    minutes=remaining % 3600 // 60,
                                                    seconds=remaining % 60))

    def save_results(self) -> None:
        """
        Method to export the analysis results as csv file

        :return: None
        """
        cur = self.cur_img if self.cur_img else {}
        dial = DataExportDialog(cur.get("key", None),
                                cur.get("file_name", None))
        code = dial.exec()
        if code == QDialog.Accepted and dial.threads:
            # Lock the ui until the export threads are done. Without this the user can close the
            # program while an export is still writing, which truncates the file
            self.export_dialog = dial
            self.export_start = time.time()
            self._set_ui_enabled(False)
            self.check_timer.start()

    def check_for_running_threads(self) -> None:
        """
        Method to keep the program locked until the running data exports are finished. Connected to
        check_timer, thus executed on the main thread every 500 ms while an export runs

        :return: None
        """
        # Guard on BOTH attributes, not just the dialog. They are written as a pair -- set together
        # in save_results, cleared together below -- so export_dialog being set does imply
        # export_start being set, but that implication is the invariant this guard is really
        # testing and nothing else records it. An edit that clears export_dialog elsewhere, or sets
        # it without stamping the start time, would turn the subtraction below into a TypeError
        # inside a 500 ms timer callback, with the UI disabled and the timer still firing.
        dial = self.export_dialog
        if dial is None or self.export_start is None:
            self.check_timer.stop()
            return
        runtime = time.time() - self.export_start
        running = [x for x in dial.threads if x.is_alive()]
        if running:
            self.prg_signal.emit(f"Exporting data, please wait... "
                                 f"({len(dial.threads) - len(running)}/{len(dial.threads)} done, "
                                 f"{runtime:.1f} secs)", 0, 100, "")
            return
        # All exports finished. Stopping the timer is not optional: it would otherwise keep firing
        # for the rest of the session, re-enabling the buttons twice a second
        self.check_timer.stop()
        errors = list(dial.errors)
        self.export_dialog = None
        self.export_start = None
        self._set_ui_enabled(True)
        if errors:
            self.prg_signal.emit(f"Data export failed after {runtime:.1f} secs -- Program ready",
                                 100, 100, "")
            self._show_worker_error("data export", "\n".join(errors))
        else:
            self.prg_signal.emit(f"Data export finished in {runtime:.1f} secs -- Program ready",
                                 100, 100, "")

    def wait_for_exports(self, timeout: float = 30) -> bool:
        """
        Method to wait for still running data exports, called before the program shuts down

        The export threads are daemons, so without this wait the interpreter would kill them
        mid-write on exit and leave truncated result files behind

        :param timeout: The maximum time to wait in seconds
        :return: True if all exports finished, False if the wait timed out
        """
        self.check_timer.stop()
        dial = self.export_dialog
        if dial is None:
            return True
        deadline = time.time() + timeout
        running = [x for x in dial.threads if x.is_alive()]
        while running and time.time() < deadline:
            self.prg_signal.emit(f"Waiting for {len(running)} running export(s) to finish...",
                                 0, 100, "")
            # Keep the window painting while waiting. Re-entrancy is not a concern here: the ui
            # was disabled when the export started and _closing blocks a second close
            QtWidgets.QApplication.processEvents()
            running[0].join(timeout=0.1)
            running = [x for x in dial.threads if x.is_alive()]
        if running:
            LOGGER.warning("Shutdown with %d export(s) still running after %s secs "
                           "-- exported files may be incomplete", len(running), timeout)
            show_error_message(title="Data export unfinished",
                               info=f"{len(running)} export(s) did not finish within {timeout:.0f} "
                                    f"seconds",
                               text="The program is closing while data is still being exported.\n"
                                    "The affected files may be incomplete and should be exported "
                                    "again.")
            return False
        return True

    def show_statistics(self) -> None:
        """
        Method to open a dialog showing various statistics

        :return: None
        """
        # Check if experiments were defined -- in any database
        exps = experiments.experiment_names()
        if not exps:
            msg = QMessageBox()
            msg.setWindowIcon(Icon.get_icon("LOGO"))
            msg.setIcon(QMessageBox.Information)
            msg.setStyleSheet(Util.load_stylesheet("messagebox.css"))
            msg.setWindowTitle("Warning")
            msg.setText("No experiments were defined")
            msg.setInformativeText("Statistics can only be displayed, if images are assigned to an experiment")
            msg.setStandardButtons(QMessageBox.Ok)
            msg.exec()
            return
        # Open dialog to select an experiment
        exp_sel_dial = ExperimentSelectionDialog()
        code = exp_sel_dial.exec()
        if code == QDialog.Accepted:
            exp = exp_sel_dial.get_selected_experiment()
            active_channels = exp_sel_dial.get_active_channels()
            stat_dialog = StatisticsDialog(experiment=exp,
                                           active_channels=active_channels)
            stat_dialog.exec()

    def show_settings(self) -> None:
        """
        Method to open the settings dialog

        :return: None
        """
        sett = SettingsDialog(self.inserter)
        # self.settings, so the dialog shows what an analysis actually uses. It is the database's
        # settings table, loaded by load_settings; the JSON supplies only the widgets. The two used
        # to disagree on nine keys -- `percent_hmax` read 0.45 in the file and 0.05 in the database
        # -- so the dialog displayed values no analysis had ever run with
        sett.initialize_from_file(os.path.join(gpaths.settings_path, "settings.json"), self.settings)
        # SettingsDialog.accept() performs the database update, the commit and the JSON save
        # itself; this block used to repeat all three. It was unreachable until accept() started
        # returning Accepted, so the repetition was never visible
        accepted = sett.exec() == QDialog.Accepted
        # A database chosen in the dialog's combobox is switched to HERE, after accept() has saved
        # the edited settings into the database they were shown from. switch_database moves the
        # connections, the settings and the image list together and reloads all three
        chosen = sett.chosen_database() if accepted else None
        if chosen:
            try:
                self.switch_database(chosen)
            except Exception as exc:                                 # noqa: BLE001
                # switch_database has already returned to the previous database; say why
                QMessageBox.warning(self, "Database not changed",
                                    f"Could not switch to {os.path.basename(chosen)}:\n{exc}")
            return
        self.check_all_item_statuses()
        self.settings = self.load_settings()

    def show_modification_window(self) -> None:
        """
        Method to open the modification dialog, allowing the user to modify automatically determined results

        :return: None
        """
        # btn_modify is disabled in the .ui until results exist, so this should be unreachable --
        # which is exactly why the guard is cheap insurance rather than dead weight. Without it the
        # method raises TypeError on a None cur_img
        if not self.cur_img:
            self.prg_signal.emit("No image selected -- nothing to modify", 0, 100, "")
            return
        # THE IMAGE roi_cache BELONGS TO, not the selected one. After an analysis the selection has
        # already advanced to the next image while roi_cache still holds the analysed one, so
        # reading cur_img here opened the editor on the next image's pixels with the analysed
        # image's nuclei -- and, because EditorView keys its writes off the handler's ident, saved
        # anything drawn against the wrong image. Reported from real use 2026-08-22; the fall back
        # to cur_img covers the paths that set roi_cache without going through either assignment
        img = self._roi_cache_img or self.cur_img
        # Load channels for image from database
        channels = [(x[1], x[2]) for x in self.requester.get_channels(img["key"])]
        editor = Editor(image=ImageLoader.load_image(img["path"]),
                        active_channels=channels,
                        roi=self.roi_cache, size_factor=self.settings["size_factor"],
                        img_name=img['file_name'],
                        x_scale=img["x_scale"], y_scale=img["y_scale"])
        editor.setWindowFlags(editor.windowFlags() |
                              QtCore.Qt.WindowSystemMenuHint |
                              QtCore.Qt.WindowMinMaxButtonsHint |
                              QtCore.Qt.Window)
        code = editor.exec()
        if code == QDialog.Accepted:
            self.create_result_table()
            self.check_all_item_statuses()

    def show_about_window(self) -> None:
        """
        Method to show the about message box

        :return: None
        """
        # Load the about text
        with open(gpaths.about_txt_path, "r", encoding="utf-8") as f:
            # Define new message box
            msg = QMessageBox()
            msg.setWindowIcon(Icon.get_icon("LOGO"))
            msg.setIcon(QMessageBox.Information)
            msg.setTextFormat(Qt.RichText)
            msg.setText(f.read())
            msg.setWindowTitle("About NucDetect")
            msg.setStyleSheet(Util.load_stylesheet("main.css"))
            msg.exec()

    def reflect_item_status_changes(self) -> None:
        """
        Method to change the image list items if the underlying image was analysed

        :return: None
        """
        self._assert_main_thread("reflect_item_status_changes")
        # This one IS reachable with no selection, unlike the other cur_img dereferences in this
        # class, which all sit under the `if self.cur_img:` in on_image_selection_change.
        # analyze_image ends with enable_signal.emit(True) immediately followed by
        # status_signal.emit(False); both are queued to the GUI thread and run in separate event
        # loop iterations, so the UI is live again before this slot runs and the user can deselect
        # in between. There is nothing to reflect onto in that state
        if not self.cur_img:
            return
        # Check if image was modified
        analysed, modified = Util.check_if_image_was_analysed_and_modified(self.cur_img["key"])
        self.cur_img["analysed"] = analysed
        self.cur_img["modified"] = modified
        item = None
        # Save the data changes to the items data
        for index in self.ui.list_images.selectionModel().selectedIndexes():
            item = self.img_list_model.get_item_at_index((index.row()))
            item.setData(self.cur_img)
        if item:
            # The same painter as the sweep. This branch used to be a third copy of the same
            # if/else, and the copy here was missing its reset arm -- a row whose analysis had just
            # been deleted kept its highlight until check_all_item_statuses next ran
            self.apply_status_background(item, analysed, modified)

    @staticmethod
    def apply_status_background(item: QStandardItem, analysed: bool, modified: bool) -> None:
        """
        Method to paint an image list item according to the state of its image

        :param item: The list item to paint
        :param analysed: Whether the image has been analysed
        :param modified: Whether its result was edited by hand
        :return: None
        """
        if analysed:
            item.setBackground(Color.ITEM_MODIFIED if modified else Color.ITEM_ANALYSED)
        else:
            # Clear the role rather than painting a "default" colour: there is no colour that
            # means "no highlight" -- any brush is drawn over the row. setData(None, ...)
            # removes the role, which is how the view falls back to the palette
            item.setData(None, Qt.BackgroundRole)

    def on_rows_revealed(self, parent: QModelIndex, first: int, last: int) -> None:
        """
        Method to mark the rows the image list has just revealed

        Connected to the model's rowsInserted, which it emits from fetchMore and from add_path.

        :param parent: The parent index of the inserted rows. Always invalid for this flat model
        :param first: The first inserted row
        :param last: The last inserted row
        :return: None
        """
        if parent.isValid():
            return
        self.check_item_statuses_in_range(first, last)

    def check_all_item_statuses(self) -> None:
        """
        Method to change the image list items if the underlying image was analysed

        :return: None
        """
        # Guarded here as well as in the range form it delegates to. This is a public entry point
        # called from three places, and the invariant the thread-affinity test enforces is that every
        # ui-mutating entry point carries the guard -- not that some caller further down does
        self._assert_main_thread("check_all_item_statuses")
        self.check_item_statuses_in_range(0, self.ui.list_images.model().rowCount() - 1)

    def check_item_statuses_in_range(self, first: int, last: int) -> None:
        """
        Method to re-derive and paint the status of the given range of image list rows

        :param first: The first row to check
        :param last: The last row to check, inclusive
        :return: None
        """
        self._assert_main_thread("check_item_statuses_in_range")
        model = self.ui.list_images.model()
        # Clamped rather than trusted: check_all_item_statuses passes rowCount() - 1, which is -1
        # on an empty list, and a reveal can in principle be reported for rows a later reset has
        # already dropped
        for index in range(max(first, 0), min(last, model.rowCount() - 1) + 1):
            item = model.get_item_at_index(index)
            data = item.data()
            analysed, modified = Util.check_if_image_was_analysed_and_modified(data["key"])
            data["analysed"] = analysed
            data["modified"] = modified
            item.setData(data)
            self.apply_status_background(item, analysed, modified)

    def on_close(self) -> None:
        """
        Will be called if the program window closes

        :return:
        """
        # Let running exports finish writing before the interpreter kills them
        self.wait_for_exports()
        # __init__ opens TWO connections -- self.connector, and self.req_connector backing
        # self.requester -- and only the first used to be closed here. They are closed
        # independently so that a failure on one cannot leak the other, and neither can stop the
        # window from closing: nothing useful remains to be done with a connection at this point
        for name, connector in (("connector", self.connector),
                                ("req_connector", self.req_connector)):
            try:
                connector.close_connection()
            except Exception:
                LOGGER.exception("Failed to close %s during shutdown", name)


class TableFilterModel(QSortFilterProxyModel):
    """
    Model used to sort the result table by value instead of by displayed text
    """

    def __init__(self, parent):
        super(TableFilterModel, self).__init__(parent)

    def column_name(self, column: int) -> str:
        """
        Method to get the header label of a source column

        :param column: The index of the column
        :return: The label, empty if there is no such column
        """
        source = self.sourceModel()
        if source is None or column < 0 or column >= source.columnCount():
            return ""
        return source.headerData(column, Qt.Horizontal, Qt.DisplayRole) or ""

    def column_index(self, name: str) -> int:
        """
        Method to find a source column by its header label

        :param name: The label to look for
        :return: The index of the column, -1 if the table does not have it
        """
        source = self.sourceModel()
        if source is None:
            return -1
        for column in range(source.columnCount()):
            if self.column_name(column) == name:
                return column
        return -1

    def lessThan(self, ind1, ind2):
        # A channel-level column describes one channel of a nucleus, so ordering by it alone
        # interleaves the channels of different nuclei -- the rows of one nucleus end up scattered
        # down the table. Sorting by the channel FIRST turns the table into one block per channel,
        # each holding exactly one row per nucleus, which is both readable and countable.
        sort_column = self.column_name(self.sortColumn())
        source = self.sourceModel()
        if source is not None and sort_column in CHANNEL_LEVEL_COLUMNS and sort_column != "Channel":
            channel = self.column_index("Channel")
            if channel >= 0:
                key1 = self.get_sort_key(source.index(ind1.row(), channel))
                key2 = self.get_sort_key(source.index(ind2.row(), channel))
                if key1 != key2:
                    # Qt applies the sort ORDER to whatever this returns, so a descending sort would
                    # reverse the blocks along with their contents. Undoing it here keeps the blocks
                    # in one order while the chosen column sorts both ways inside them
                    if self.sortOrder() == Qt.DescendingOrder:
                        return key1 > key2
                    return key1 < key2
        return self.get_sort_key(ind1) < self.get_sort_key(ind2)

    def get_sort_key(self, index: QModelIndex) -> Tuple[Tuple[int, float, str], ...]:
        """
        Method to get the sort key of the given source index

        :param index: The index of the cell to get the key for
        :return: The sort key stored for the cell, derived from its text if it has none
        """
        source = self.sourceModel()
        key = source.data(index, SORT_ROLE)
        # Rows created outside create_table_row carry no precomputed key
        if key is None:
            key = create_sort_key(source.data(index, Qt.DisplayRole))
        return key


class ImageListModel(QAbstractListModel):
    """
    Class to lazy load needed image list items
    """

    def __init__(self, parent=None, paths: Sequence[str] = (), page_size: int = 30):
        """
        Sequence, not List, and the default is an empty tuple: set_paths copies what it is given
        into a list the model owns, so nothing here ever mutates the argument. A mutable [] default
        would be shared across every instance constructed without paths.

        :param paths: The image paths that are the basis of the items
        """
        super().__init__(parent)
        self.page_size = page_size
        self.set_paths(paths)
        self._cache = {}

    def set_paths(self, paths: Sequence[str]):
        # Store a copy: the model owns its path list, so callers mutating their own list
        # (e.g. NucDetect.loaded_files) cannot silently desynchronise the model behind its back.
        # Sequence rather than List for the same reason -- the argument is only read and copied
        self.beginResetModel()
        self._paths = list(paths)
        self._current_paths = self._paths
        self.current_index = 0
        self._cache = {}
        self.endResetModel()

    def clear(self) -> None:
        """
        Method to remove all paths and cached items from the model

        Clearing is a model reset rather than a removeRows() call on purpose: nesting
        beginRemoveRows (inside removeRows) within a beginResetModel block is an invalid Qt call
        sequence. Anything that needs to empty the model must come through here.

        Note Qt drops the selection on a reset WITHOUT emitting selectionChanged, so callers are
        responsible for resyncing anything derived from the selection.

        :return: None
        """
        self.beginResetModel()
        self._paths = []
        self._current_paths = self._paths
        self.current_index = 0
        self._cache = {}
        self.endResetModel()

    def add_path(self, path: str) -> bool:
        """
        Method to append a single path to the model

        :param path: The path to append
        :return: True if the path was added, False if it was already present
        """
        if path in self._paths:
            return False
        # Append only, never insert: _cache is keyed by absolute row index, so inserting
        # mid-list would make every cached item beyond it map to the wrong path
        if self.current_index == len(self._paths):
            # Everything is revealed, so reveal the new row as well
            row = self.current_index
            self.beginInsertRows(QModelIndex(), row, row)
            self._paths.append(path)
            self.current_index += 1
            self.endInsertRows()
        else:
            # Still paginating: only extend the backing list. Announcing an insert beyond
            # rowCount() would contradict what the view currently believes.
            self._paths.append(path)
        return True

    def removeRows(self, row: int, count: int = 1, parent: QModelIndex = QModelIndex()) -> bool:
        if parent.isValid() or count <= 0 or row < 0 or row + count > len(self._paths):
            return False
        self.beginRemoveRows(QModelIndex(), row, row + count - 1)
        del self._paths[row:row + count]
        # _cache is keyed by absolute row index, so every entry from `row` on now points at
        # the wrong path -> drop them and let them be recreated lazily
        self._cache = {k: v for k, v in self._cache.items() if k < row}
        self.current_index = max(0, self.current_index - count)
        self.endRemoveRows()
        return True

    def canFetchMore(self, parent: QModelIndex) -> bool:
        if parent.isValid():
            return False
        # current_index is a count of revealed items, not a page number
        return self.current_index < len(self._current_paths)

    def fetchMore(self, parent: QModelIndex) -> None:
        if parent.isValid():
            return
        # Get the number of items to fetch
        remainder = len(self._current_paths) - self.current_index
        items_to_fetch = min(remainder, self.page_size)
        if items_to_fetch == 0:
            return
        self.beginInsertRows(QModelIndex(), self.current_index, self.current_index + items_to_fetch - 1)
        self.current_index += items_to_fetch
        self.endInsertRows()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else self.current_index

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> Any:
        """
        Method to provide the data of the item at the given index for the given role

        Returns None, not 0, when there is nothing to provide. Qt queries this for *every* role --
        decoration, size hint, tooltip, check state and so on -- and None is how PyQt spells an
        invalid QVariant, i.e. "no value for this role". A 0 is a valid answer to most of those
        questions and would be acted on: a zero size hint, an unchecked check box, a decoration.

        :param index: The index of the item
        :param role: The role to provide data for
        :return: The data for the given role, or None if there is none
        """
        # Check if the index is valid
        if not index.isValid():
            return None
        # Check if the row is inside the available boundaries. The comparison is >=, not >: at
        # exactly len(self._paths) the row is one past the end, and get_item_at_index would raise
        # an IndexError on self._paths[index] -- the case the guard exists to prevent.
        #
        # It is deliberately against _paths and NOT against rowCount(): rowCount returns
        # current_index, the lazy-loading cursor, which is how many rows have been revealed so far,
        # not how many exist. Guarding against it would reject valid rows that fetchMore is about
        # to reveal
        row = index.row()
        if row >= len(self._paths) or row < 0:
            return None
        return self.get_item_at_index(row).data(role)

    def setData(self, index: QModelIndex, value, role=Qt.EditRole) -> bool:
        """
        Method to set the data of the item at the given index

        :param index: The index of the item to change
        :param value: The value to set
        :param role: The role to set the value for
        :return: True if the value was set, False otherwise
        """
        if role != Qt.EditRole or not index.isValid():
            return False
        row = index.row()
        if row >= len(self._paths) or row < 0:
            return False
        # Via get_item_at_index, not self._cache[row]: the cache is populated lazily, so a row that
        # has not been displayed yet is simply absent and a direct lookup raises KeyError
        self.get_item_at_index(row).setData(value, role)
        # Without this, views keep showing the old value until something else forces a repaint
        self.dataChanged.emit(index, index, [role])
        return True

    def get_item_at_index(self, index: int) -> QStandardItem:
        """
        Method to get the item at the specified index

        :param index: The index of the item
        :return: The item
        """
        if index not in self._cache:
            self._cache[index] = Util.create_list_item(self._paths[index])
        return self._cache[index]


def show_error_message(title: str, info: str, text: str) -> None:
    """
    Function to display an error message. Must only be called from the main thread

    :param title: The title of the message box
    :param info: The informative text of the message box
    :param text: The text of the message box
    :return: None
    """
    msg = QMessageBox()
    msg.setIcon(QMessageBox.Critical)
    msg.setWindowIcon(Icon.get_icon("LOGO"))
    msg.setStyleSheet(Util.load_stylesheet("messagebox.css"))
    msg.setText(text)
    msg.setInformativeText(info)
    msg.setWindowTitle(title)
    msg.exec_()


def exception_hook(exc_type, exc_value, traceback_obj) -> None:
    """
    General exception hook to display error message for user. Only covers the main thread, worker
    threads are covered by thread_exception_hook
    :param exc_type: Type of the exception
    :param exc_value: Value of the exception
    :param traceback_obj: The traceback object associated with the exception
    :return: None
    """
    # Show error message in GUI
    time_string = time.strftime("%Y-%m-%d, %H:%M:%S")
    text = "During the execution of the program, following error occured:\n" \
           f"{''.join(traceback.format_exception(exc_type, exc_value, traceback_obj))}"
    # Must reach the log file: started via pythonw.exe or as a packaged build there is no console,
    # so a printed traceback would be lost and the crash could not be diagnosed afterwards
    LOGGER.critical("Unhandled exception on the main thread:\n%s", text)
    show_error_message(title="An error occured during execution",
                       info=f"An {exc_type.__name__} occured at {time_string}",
                       text=text)


def thread_exception_hook(args) -> None:
    """
    Exception hook for worker threads. Routes the error into the main window, which displays it on
    the main thread. Acts as backstop for threads which are not covered by NucDetect._run_guarded

    :param args: The named tuple provided by threading.excepthook
    :return: None
    """
    text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    thread_name = getattr(args.thread, "name", "a background task")
    LOGGER.critical("Unhandled exception in thread %s:\n%s", thread_name, text)
    # The message box must not be created from this thread, so the error is emitted as signal
    if _MAIN_WINDOW is not None:
        _MAIN_WINDOW.err_signal.emit(thread_name, text)


def prewarm_analysis_jit() -> None:
    """
    Compile the numba-jitted ellipse path, so the first analysis does not have to

    **Why this exists.** ~27 `@njit` functions compile on their first call, and the cost lands
    almost entirely in ellipse parameter calculation: measured 2.239 s for the first real pass in a
    cold process against 0.001 s once warm. That is a stall the user sees at ~98.7 % of the progress
    bar, on the first analysis after every launch, and the progress weights deliberately model warm
    runs only -- so the bar sits still there rather than misreporting.

    **A synthetic ROI, driven through the real method.** Calling `calculate_ellipse_parameters` on a
    throwaway ROI compiles exactly the signatures the real call needs, because numba compiles per
    type signature and the area is a plain list of `(row, first_col, length)` int tuples either way.
    Reaching into the jitted functions directly would compile whatever signature this function
    happened to spell, which could drift from the real one without anything failing -- the warm-up
    would simply stop working.

    **NOT numba's `cache=True`**, which was used here once and removed: it keys on a function's own
    bytecode and does not reliably invalidate on the jitted helpers it calls, so editing one can
    leave a stale compiled caller silently running the old logic.

    **Batch analysis is deliberately not covered.** Its workers are separate processes that do not
    inherit anything compiled here, and each pays its own compilation on its first image --
    concurrently, which is what warming them in the pool initializer would also do. There is no
    saving there to collect.

    :return: None
    """
    try:
        start = time.time()
        warm = ROI(main=True, channel="Blue", auto=True)
        # A small filled block. The values are irrelevant; only their TYPES reach the compiler
        warm.set_area([(row, 5, 12) for row in range(5, 17)])
        warm.calculate_ellipse_parameters()
        LOGGER.info("Analysis routines compiled in %.2f secs", time.time() - start)
    except Exception:
        # An optimisation must never take down the application it is speeding up. A failure here
        # costs the first analysis a stall, which is exactly the shipped behaviour without it
        LOGGER.exception("Pre-compiling the analysis routines failed -- the first analysis will "
                         "pay the compilation instead")


def main() -> None:
    """
    Function to start the program

    :return: None
    """
    global _MAIN_WINDOW
    # Configure logging before anything else, so even a failure during start-up is recorded
    configure_logging()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        sys.excepthook = exception_hook
        threading.excepthook = thread_exception_hook
        app = QtWidgets.QApplication(sys.argv)
        app.setWindowIcon(Icon.get_icon("LOGO"))
        pixmap = QPixmap(os.path.join(gpaths.logo_dir, "banner_norm.png"))
        splash = QSplashScreen(pixmap)
        splash.show()
        splash.showMessage("Checking for thumbnails...")
        LOGGER.info("Check files for thumbnails...")
        # Count number of available images
        # ONLY image files, and this filter is the whole of the fix for a startup crash.
        #
        # This walk used to thumbnail EVERY file it found. A single non-image file in
        # ~/NucDetect/images -- a .txt, a spreadsheet, a stray note -- reached io.imread and
        # killed the application during the splash screen with "Could not find a backend to open
        # ... with iomode 'r'". Reported from real use on 2026-08-22, with .txt files there.
        #
        # The folder is the user's own and nothing stops them keeping other files in it, so
        # filtering is the correct behaviour rather than a guard against the impossible.
        images = []
        for root, dirs, files in os.walk(gpaths.images_path):
            images.extend(os.path.join(root, f) for f in files
                          if os.path.splitext(f)[1].lower() in Util.IMAGE_FORMATS)
        total = len(images)
        file_index = 1
        for image in images:
            msg = f"{file_index: 04d}:{total: 04d} checked..."
            # Deliberately not logged: this is a transient progress indicator that overwrites
            # itself on one console line, not a diagnostic worth a line in the log file
            print(msg, end="\r", flush=True)
            splash.showMessage(msg)
            Util.create_thumbnail(image)
            file_index += 1
        # Close the in-place progress line before anything else writes to the console
        print()
        LOGGER.info("All files checked for thumbnails, starting...")
        try:
            main_win = NucDetect()
        except schema_version.OutdatedDatabase as exc:
            # Declined, or the conversion failed: there is no database to work with
            LOGGER.error("NucDetect cannot start: %s", exc)
            splash.close()
            QMessageBox.warning(None, "NucDetect cannot start",
                                f"The database has to be converted before NucDetect can use it. "
                                f"Start the program again to convert it.\n\n{exc}")
            sys.exit(1)
        _MAIN_WINDOW = main_win
        splash.finish(main_win)
        main_win.show()
        # AFTER show(), on a background thread, and deliberately not during the splash screen: the
        # compilation costs a few seconds and would lengthen EVERY launch, including the ones where
        # nobody analyses anything. Started here the window is already usable, and by the time an
        # image has been loaded and Analyse pressed it has long finished. Romano's call, 2026-08-22.
        #
        # A daemon thread, so it cannot hold the application open if someone quits immediately; it
        # touches no Qt object and no database, only numba
        threading.Thread(target=prewarm_analysis_jit, name="jit-prewarm", daemon=True).start()
        sys.exit(app.exec_())


if __name__ == '__main__':
    # Necessary for packaging
    multiprocessing.freeze_support()
    main()
