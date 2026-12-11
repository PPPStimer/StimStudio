# Changelog

All notable changes to StimStudio are recorded here, briefly.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [1.2.0] — 2026-12-11

### Added
- The window title ends with "CPU render - may cause stability problems" when OpenGL has no GPU and runs on the CPU (Mesa llvmpipe and similar, e.g. in a virtual machine).
- README: Linux needs `sudo apt install libportaudio2` for the sound card outputs (otherwise "PortAudio library not found"), and the note on CPU rendering in virtual machines.
- **Stage lengths** for activities with stages: tick **Edit stage lengths** in the inspector and drag the handles on the slider strip under the graph in the Pattern editor (Shift moves the later stages too). A longer stage keeps going, a shorter one ends early; each stage's own randomness no longer depends on the stages before it, so moving one border keeps the rest.
- Generators **Edging** (build → edge → drop → rest cycles with rising peaks) and **Stroke designer** (strokes with set position, length, speed, grip and shape) in the new browser group *Scenes*; **Bouncing ball** and **Surf** in the new group *Physical models*. All have stages.
- **StimVid analysis import** (File → Import StimVid analysis…, also offered when a video with a `<name>.stimvid.json` next to it is opened): the action segments StimVid mapped to generators become clips on a "StimVid actions" track whose level follows the video's motion (envelope depth), plus scene-cut / segment markers and optionally a "StimVid motion" pulse track — one undo step. Reads `.stimvid.json` versions 1 and 2.
- Triphase generator **Squeeze (centre ↔ edge)**: the point breathes out toward an electrode, a rotating or random direction and back.
- **Automation of clip and master effects**: the *Automate* buttons now work in every effect card; a clip or master parameter gets an envelope strip in its card (clip curves move with the clip's content through moves, splits and trims; master strips follow the song editor's view and show the playhead).
- **Funscript export of triphase tracks for restim**: position as `.alpha` / `.beta` (alpha towards N, beta towards L), `.volume` and the frequency lane as `.pulse_frequency` or `.frequency` (Triphase row in the export dialog).
- The donation and thank-you windows say when a newer StimStudio release is on GitHub, with a **Download** button to the release page.
- **Search and favourites** in the browser: a search field on the Generators and Presets tabs, and a ★ Favourites group (right-click → Add to favourites).
- **Clip groups**: Ctrl+G / Ctrl+Shift+G; a group selects, moves, copies and deletes together, Alt+click picks one clip; copies get a group of their own.
- **Variations** of a clip (Ctrl+Shift+V): mutated copies with previews and what changed; Use, Add, Evolve; by default never louder than the original.
- **restim funscript import**: an alpha / beta / volume / pulse_frequency set becomes a triphase clip (one file brings its siblings; a new triphase track when needed).
- **Power keys**: Alt+Up/Down (A+B), Alt+Q/A (A), Alt+W/S (B) with a step and an upward ramp, set in Transport → Power → Power keys….
- **Session log** (Tools → Session log…): time, length, power peak / average, PANIC, clips played and a note per session; CSV export; can be turned off.
- **Windows program**: `tools/build_exe.py` builds `StimStudio.exe` (PyInstaller, one folder, no console) in a clean environment, self-tests it and packs `StimStudio-<version>-win64.zip` with `SHA256SUMS`, LICENSE and third-party notices.
- The **Release** workflow: a pushed version tag builds the Windows program on GitHub and makes the release page with the zip, `SHA256SUMS` and the CHANGELOG notes.
- `--selftest [REPORT]`: checks presets, rendering, the sound and video libraries, the outputs, Qt plugins and the main window, without playing anything; exit code = failed checks.
- **Packages**: File → Pack project (.stimzip) puts the project and its media in one archive; File → Open unpacks a .stimzip into a folder next to it.
- **Clip time stretch**: Ctrl+drag the right edge of a generator or pulse clip, or Stretch (10–1000 %) in the inspector; the content plays slower or faster with the same frequencies. Splits, `.parthwl` and projects keep it.
- **Convert track (standard ↔ triphase)** (Track menu, track header right-click): a converted copy below, the original muted; standard → triphase by channel levels (A → L, B → R) or A/B balance → position.
- **Hold to pause** (hold H, or the Hold button): the output fades out while held and comes back smoothly on release; the return time is set in Power keys….
- **Watchdog**: if the program stops responding for 3 s during output, the output is silenced from a separate thread and stopped.
- **Project report (PDF)** (File menu): summary, output level graph with safety findings and markers, tracks, generators, effects, safety check, markers and clips.
- **Customize shortcuts** (Help menu, also from the Keyboard shortcuts window): any command, tool, power key or Hold gets another key or none; reset one or all to the defaults; duplicates shown. PANIC stays on Esc.
- **Interactive tour** on the first start (Help → Interactive tour… to repeat) and **Help → Open demo project**.
- **Interface languages**: View → Language, and on the first page of the tour at the first start (with **Restart in this language**) — Russian, German, Spanish, Chinese, Japanese or English (System follows Windows); applied at the next start. `tools/i18n_extract.py` reports coverage and missing strings.
- **Generator plugins** (Tools → Plugins…): your own generators as Python files in `%APPDATA%\StimStudio\generators`, with the same controls, presets, variations and automation as the built-in ones. Plugins are off by default. Each file must be trusted (its sha256 is remembered, and a changed file must be trusted again). A broken file or a failing `render` can't take the program down: it is reported and plays silence. **Create example** writes a commented template.
- Projects store the rendered pulses of plugin clips, so they play where the plugin is missing. Such clips show "Missing generator: …" and are kept unchanged when saved. Presets of plugin generators play from their cache.
- **Community projects** (File → Community projects…, on by default): ready-made projects for the open video from a public GitHub list.
  - The video is matched on this computer by a fingerprint (size + three 1 MiB chunks), or by the same duration and file name or size.
  - Download & open checks the package's sha256, unpacks it next to the video, points it at your file and starts at power 0.
  - **Publish to community…** packs the project without video and audio files (and without local folder names) and opens a pre-filled GitHub issue.
  - The template of the community repository (rules, index, checks, rating workflow) is in `tools/community_repo/`.
- `tools/make_screenshots.py` renders the README screenshots and GIFs off screen from a demo project (temporary settings, never the real desktop).

### Changed
- Clip effect automation runs in the clip's source time (it used to be timeline time, so a moved clip lost its curve).
- README states the current version (it still said 1.0.0).
- README: a sentence in the screen-check note was printed twice.
- README: new screenshots and GIFs (a playing project at the top, the main window, video, generators, variations, plugins, community projects, the tour), a download link to the Windows program and a *New in 1.2* list. `docs/1.JPG` and `docs/3.JPG` are replaced by `docs/stimstudio-*.png/gif`.
- Presets (`.parthwl`) store WAV-import file paths relative to the preset, with the absolute path as a fallback, so a preset folder can be moved with its sounds.

### Fixed
- Customize shortcuts, and every other list or table with striped rows: the stripes and column headers were nearly white in the dark theme. The current key also showed in brighter white than the rest of the row.

## [1.1.0] — 2026-11-27

### Added
- **Output signal monitor** in the Output dock (audio outputs only): a two-channel oscilloscope (window 2 ms – 1 s, trigger on A or B, Hold), a spectrum with the strongest frequency per channel, an XY (Lissajous) view with the phase of B against A, and RMS / peak meters in dBFS. It shows what the sound card actually receives, after power, mute, soft start and fades.
- **Video fast-forward x2 / x5 / x10** in the Video dock. A playing output pauses with its usual fade and resumes from the new spot with soft start when fast-forward is turned off. PANIC, Stop or reaching the end cancels the resume.
- **Funscript export** (File → Export funscript, or Export… → Funscript): amplitude and frequency of channels A and B. Writes four files (`.amp_a/.amp_b/.freq_a/.freq_b`) or one multi-axis file, with point simplification (tolerance) and range / stems support. Exported files import back onto the same lanes.
- **Signal summary** in the export dialog for WAV / FLAC: format, sample rate, length, file size, mode, frequencies, wave shape, triphase handling, level and the settings source, shown before Export / Cancel.
- **View → Interface size** (applied at the next start) and `--scale X` on the command line: 110–200 % scales everything on top of the Windows display scale, 80–90 % makes the text smaller.
- `tools/ui_audit.py`: the interface on other screen sizes and display scales, checked on one monitor — 18 profiles (1366×768 to 3840×2160, at 80 %, 100 % and the usual Windows scales), screenshots plus a report of cut text, contents cut by scroll areas, windows larger than the screen and a hidden PANIC button; `tests/test_ui_scale.py` runs it on the three tightest profiles.
- **Marker window** with a name and a colour (swatches or any colour). It opens on Shift+M, on a double-click on the ruler and on a double-click on a flag; Cancel adds nothing. New markers start with the colour used last.

### Changed
- Audio (continuous): the tone's pitch range can be set anywhere from 20 Hz to 20 kHz (was 500–1000 Hz only; the default stays 500–1000 Hz). Audio (wavelet): carrier up to 20 kHz (was 8 kHz).
- Tabs (tabbed docks, Browser, Effects) follow the theme: the active tab blue, the others grey, white text. The native Windows style drew them light, unreadable under the theme's light text.
- The Output panel's sound device list shows whole device names (they were cut at 48 characters); the field narrows and the list and tooltip show the full name.
- File → Export audio now opens the export dialog (set to WAV) instead of writing right after the file dialog.
- The marker context menu has a single "Name and colour…" entry instead of separate Rename / Colour.

### Fixed
- Interface size 80 % / 90 % no longer leaves display faults (tabs drawn over panels, tree arrows on the wrong rows, old pixels until playback repainted the window): Qt can't draw at a device pixel ratio under 1, so below 100 % only the text gets smaller.
- The interface on small screens and at large display scales: the main window no longer grows past the screen (on first start it was 1520 px tall even on 1920×1080 at 100 %, and at 150 % it could not fit at all). Docks and big windows (Color rhythm, Triphase audio, Session builder, Video analysis, Beat marks from peaks) scroll instead, dialogs are sized to the screen, and a window saved on a bigger monitor is brought back onto the screen.
- PANIC stays in sight in a narrow window (its own toolbar; it used to fold into the » menu), and tabbed docks show whole names instead of "Insp…".
- The Output panel no longer cuts its right side in a narrow dock (a long sound card name or the key hint made it wider than the dock; it now wraps and scrolls), and the right dock column starts at least ~320 px wide on small screens.
- The frequency fields of the Output panel keep the exact Hz typed (some values came back 1 Hz lower, e.g. 50 → 49).
- Cut text: the Output panel's number fields (1000 Hz), the export dialog's signal summary (wrapped lines), clip beat-mark labels raised from 9 to 10 px.
- Howl activities Luxury HJ, Penetration, Sliding vibrator, Chaos and Succubus now show their stages in the Pattern editor (◀ Stage / Fit stage / Stage ▶), like Infinite licks. A Luxury HJ bonus burst is a stage of its own and freezes into manual mode with new Bonus (A / B) and Bonus speed parameters.

## [1.0.0] — 2026-11-05

First public release.

- Multitrack song editor with standard, triphase, modulator (audio) and video tracks; clips, fades, crossfades, envelopes, markers, loop, undo.
- Generators: Howl activities, shapes, rhythm (Euclidean, polyrhythm, groove), electrotherapy, tactile illusions, noise and chaos, breath and body, manual draw / steps, triphase; beat marks and pattern clips.
- Effects per clip, per track and on the master; automation of effect parameters; modulation routes from audio.
- Outputs: Coyote 3 via the Howl app (remote API), audio (continuous / wavelet, phase-true triphase), Intiface / Buttplug, dry run; power limits, soft start, mute, PANIC on Esc.
- Import of audio (to lanes or as a modulator, two-channel and three-phase), funscript, beat timestamps (CSV), .hwl and .parthwl; video sync with filmstrip, motion → stim, scene cuts → markers, colour rhythm.
- Export of .hwl and WAV / FLAC (mix or stems, whole project / loop / selection); presets; session builder; safety check; live recording; autosave and recovery.
