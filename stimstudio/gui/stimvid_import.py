"""StimVid import dialog: where the video starts and what to bring in.

A ``.stimvid.json`` (written by the separate StimVid program) holds the
video's motion signal, scene cuts and action segments mapped to generator
clips; ``io.stimvid_import`` turns it into tracks and markers.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout,
                             QLabel, QVBoxLayout)

from ..io.stimvid_import import StimVidAnalysis, StimVidImportOptions
from . import metrics, theme


def analysis_summary(analysis: StimVidAnalysis) -> str:
    """One-line description: video, length, segments, clips, seconds per action."""
    n_clips = len(analysis.clips())
    parts = [analysis.video or "(video name not stored)",
             theme.format_time(analysis.duration_s, 1),
             f"{len(analysis.segments)} segment(s)", f"{n_clips} clip(s)",
             f"{len(analysis.cuts_s)} cut(s)"]
    actions = ", ".join(f"{a} {s:.0f} s" for a, s in analysis.action_seconds().items())
    line = " · ".join(parts)
    return f"{line}\n{actions}" if actions else line


class StimVidImportDialog(QDialog):
    def __init__(self, analysis: StimVidAnalysis, default_offset_s: float = 0.0, parent=None):
        super().__init__(parent)
        self.analysis = analysis
        self.setWindowTitle("Import StimVid analysis")
        self.setMinimumWidth(metrics.cap_to_screen(480, parent))
        lay = QVBoxLayout(self)
        info = QLabel(analysis_summary(analysis))
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(info)

        has_clips = bool(analysis.clips())
        grid = QGridLayout()
        grid.addWidget(QLabel("Video starts at"), 0, 0)
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-3600.0, 86400.0)
        self.offset.setDecimals(3)
        self.offset.setSingleStep(0.1)
        self.offset.setSuffix(" s")
        self.offset.setValue(float(default_offset_s))
        self.offset.setToolTip("Timeline position of the video's first frame")
        grid.addWidget(self.offset, 0, 1)

        self.actions = QCheckBox("Actions track (generator clips)")
        self.actions.setChecked(has_clips)
        self.actions.setEnabled(has_clips)
        if not has_clips:
            self.actions.setToolTip("This file has no action segments: analyse the video "
                                    "with --segments in StimVid")
        grid.addWidget(self.actions, 1, 0, 1, 2)
        grid.addWidget(QLabel("Follow motion (envelope depth)"), 2, 0)
        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.0, 1.0)
        self.depth.setSingleStep(0.05)
        self.depth.setDecimals(2)
        self.depth.setValue(StimVidImportOptions.envelope_depth)
        self.depth.setToolTip("How far the actions track's level drops where the video "
                              "moves little (0 = no envelope)")
        grid.addWidget(self.depth, 2, 1)
        self.actions.toggled.connect(self.depth.setEnabled)
        self.depth.setEnabled(has_clips)
        self.motion = QCheckBox("Motion track (pulse clip from the motion signal)")
        self.motion.setChecked(not has_clips and analysis.n_samples > 0)
        self.motion.setEnabled(analysis.n_samples > 0)
        grid.addWidget(self.motion, 3, 0, 1, 2)
        self.cuts = QCheckBox(f"Markers at scene cuts ({len(analysis.cuts_s)})")
        self.cuts.setChecked(True)
        grid.addWidget(self.cuts, 4, 0, 1, 2)
        self.segment_markers = QCheckBox(f"Markers at segment starts ({len(analysis.segments)})")
        self.segment_markers.setEnabled(bool(analysis.segments))
        grid.addWidget(self.segment_markers, 5, 0, 1, 2)
        lay.addLayout(grid)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def options(self) -> StimVidImportOptions:
        return StimVidImportOptions(
            offset_s=self.offset.value(),
            actions=self.actions.isChecked() and self.actions.isEnabled(),
            envelope_depth=self.depth.value(),
            motion_track=self.motion.isChecked() and self.motion.isEnabled(),
            cut_markers=self.cuts.isChecked(),
            segment_markers=self.segment_markers.isChecked())
