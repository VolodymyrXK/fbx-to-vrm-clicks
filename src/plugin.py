"""FBX to VRM in a couple of clicks — Astra plugin.

Wraps the converter engine (engine/): MMD (.pmx/.pmd), FBX and VRM models become VRM 0.x / 1.0
avatars. The assistant gets three tools; the full editor (3D preview, physics, materials) opens in the
user's browser.
"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time

from astra_plugin_sdk import Plugin, tool, ui_call, ui_slot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "src", "engine")
if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)

MODEL_EXT = (".pmx", ".pmd", ".fbx", ".vrm")
PHYSICS = ("anime", "realistic", "stiff", "soft", "dance", "heavy", "mmd")


def _load_locales():
    out = {}
    d = os.path.join(ROOT, "locales")
    try:
        for f in os.listdir(d):
            if f.endswith(".json"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out[f[:-5]] = json.load(fh)
    except (OSError, ValueError):
        pass
    return out


LOCALES = _load_locales()


def _choice(value, family, ids):
    """a dropdown value from the settings -> its id, whatever form Astra stored it in: the id itself, the
    $key, the bare key or the label in any language (also labels of older plugin versions)"""
    v = str(value or "").strip()
    if v in ids:
        return v
    key = v.lstrip("$")
    for i in ids:
        if key == "config.%s.%s" % (family, i):
            return i
    for loc in LOCALES.values():
        for i in ids:
            if loc.get("config.%s.%s" % (family, i)) == v:
                return i
    return None


OLD_PHYSICS = {"Плавный (стрим, VTuber)": "soft", "Аниме": "anime", "Реалистичный": "realistic", "Жёсткий": "stiff",
               "Динамичный (танцы)": "dance", "Тяжёлый (длинные волосы, плащи)": "heavy", "Как в MMD": "mmd"}

MSG = {
    "no_file": {"ru": "Файл модели не найден: %s", "en": "Model file not found: %s"},
    "bad_ext": {"ru": "Нужен файл .pmx, .pmd, .fbx или .vrm, а получен: %s",
                "en": "Expected a .pmx, .pmd, .fbx or .vrm file, got: %s"},
    "tip": {"ru": "Для более точной настройки (физика, выражения, материалы, скелет) откройте модель в редакторе "
                  "(open_vrm_editor) — настройки сохранятся и будут использованы при следующей конвертации. "
                  "Исходный файл остался на месте.",
            "en": "For more precise tuning (physics, expressions, materials, skeleton) open the model in the editor "
                  "(open_vrm_editor); its settings are reused by the next conversion. The original file was kept."},
    "no_model": {"ru": "(без модели)", "en": "(no model)"},
}

_LOCK = threading.Lock()  # the converter keeps module-level caches: one conversion at a time


def _clean_path(p):
    p = (p or "").strip().strip('"').strip("'").strip()
    return os.path.abspath(os.path.expandvars(os.path.expanduser(p))) if p else ""


def _as_bool(v, default):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default if v is None else bool(v)


def _as_num(v, default):
    try:
        x = float(v)
        return x if x == x else default
    except (TypeError, ValueError):
        return default


def _output_for(src, output, folder):
    """where the VRM goes: the given path, else the settings folder, else next to the model; never over
    the source file itself"""
    if output:
        dst = _clean_path(output)
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.splitext(os.path.basename(src))[0] + ".vrm")
        elif not dst.lower().endswith(".vrm"):
            dst += ".vrm"
    else:
        d = _clean_path(folder) if folder else os.path.dirname(src)
        dst = os.path.join(d, os.path.splitext(os.path.basename(src))[0] + ".vrm")
    if os.path.normcase(os.path.realpath(dst)) == os.path.normcase(os.path.realpath(src)):
        b, e = os.path.splitext(dst)
        dst = b + "_converted" + e
    return dst


def _convert_sync(src, dst, cfg, vrm_version, use_editor_edits, animations):
    import converter  # heavy (numpy, PIL): loaded on first use, not at start-up
    lines = []

    def log(s):
        lines.append(str(s))

    with _LOCK:
        kw = None
        edits = None
        if use_editor_edits:
            try:
                import app as _app
                st = _app.load_sidecar(src)
                if st:
                    kw = _app.settings_kwargs(st)
                    edits = _app.sidecar(src)
            except Exception as e:  # a broken edits file must not stop a plain conversion
                log("! правки из редактора не прочитаны: %s" % e)
        if kw is None:
            phys = _choice(cfg.get("physics"), "physics", PHYSICS) or OLD_PHYSICS.get(
                str(cfg.get("physics") or "").strip(), "soft")
            kw = dict(physics=phys if phys in PHYSICS else "soft",
                      tex_quality="best" if _as_bool(cfg.get("best_textures"), False) else "normal",
                      max_texture=4096 if _as_bool(cfg.get("best_textures"), False) else 2048,
                      target_mb=max(0.0, _as_num(cfg.get("max_mb"), 0.0)),
                      ru_names=_as_bool(cfg.get("ru_names"), False))
        if vrm_version in (0, 1):
            kw["vrm_version"] = vrm_version
        elif "vrm_version" not in kw:
            kw["vrm_version"] = 1 if str(cfg.get("vrm_version", "0")).replace("VRM", "").strip().startswith("1") else 0
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        converter.convert(src, dst, log=log, **kw)
        anim_files = []
        ids = (animations or "").strip()
        if ids:
            import vrma
            want = "all" if ids.lower() == "all" else [x.strip() for x in ids.split(",") if x.strip()]
            known = set(vrma.load_anims())
            if want != "all":
                bad = [x for x in want if x not in known]
                want = [x for x in want if x in known]
                if bad:
                    log("! неизвестные анимации: %s" % ", ".join(bad))
            if want:
                with open(dst, "rb") as f:
                    res = vrma.export_for_vrm(f.read(), dst, want, log=log)
                if isinstance(res, (list, tuple)):
                    anim_files = [str(x) for x in res]
    return lines, kw["vrm_version"], edits, anim_files


@ui_slot("settings.custom", "editor.html", id="editor", label="$ui.editor.label")
class FbxToVrmClicks(Plugin):
    """Astra plugin: FBX to VRM in a couple of clicks."""

    def _lang(self):
        """"Plugin language" setting: forced Russian / English, or the language Astra runs in"""
        cfg = self.config if isinstance(self.config, dict) else {}
        forced = _choice(cfg.get("language"), "language", ("auto", "ru", "en"))
        if forced in ("ru", "en"):
            return forced
        try:
            lang = str(self.language or "")
        except Exception:
            lang = ""
        return "en" if lang.lower().startswith("en") else "ru"

    def _t(self, key):
        return MSG[key][self._lang()]

    @tool("Convert a 3D character model (MMD .pmx/.pmd, FBX or VRM file on this computer) into a VRM avatar. "
          "Returns the path of the saved .vrm file. Use when the user asks to make a VRM from a model file.")
    async def convert_to_vrm(self, path: str, output: str = "", vrm_version: int = -1,
                             use_editor_edits: bool = True, animations: str = ""):
        """path: the model file. output: optional .vrm path or folder (default: next to the model, or the
        folder from the plugin settings). vrm_version: 0 = VRM 0.x, 1 = VRM 1.0, -1 = from settings.
        use_editor_edits: apply the tweaks saved for this model in the editor. animations: optional
        comma-separated built-in animation ids (or "all") saved next to the VRM as .vrma files."""
        src = _clean_path(path)
        if not src or not os.path.isfile(src):
            raise ValueError(self._t("no_file") % (path or "-"))
        if not src.lower().endswith(MODEL_EXT):
            raise ValueError(self._t("bad_ext") % os.path.basename(src))
        cfg = self.config if isinstance(self.config, dict) else {}
        dst = _output_for(src, output, cfg.get("output_folder"))
        try:
            vv = int(vrm_version)
        except (TypeError, ValueError):
            vv = -1
        lines, used_v, edits, anim_files = await asyncio.to_thread(
            _convert_sync, src, dst, cfg, vv, _as_bool(use_editor_edits, True), animations)
        size_mb = os.path.getsize(dst) / 1048576.0 if os.path.isfile(dst) else 0.0
        warnings = [l.strip() for l in lines if l.strip().startswith("!")]
        return {
            "ok": True,
            "vrm": dst,
            "vrm_version": "1.0" if used_v == 1 else "0.x",
            "size_mb": round(size_mb, 1),
            "editor_edits_used": edits or "",
            "animations": anim_files,
            "warnings": warnings[:20],
            "log_tail": [l for l in lines if l.strip()][-12:],
            "source_kept": os.path.isfile(src),
            "tip": self._t("tip"),
        }

    @tool("Open the VRM editor (VRM converter: 3D preview, physics, colliders, materials, expressions) in the "
          "browser, optionally with a model file already loaded. Use when the user asks to open the VRM converter "
          "or VRM editor.")
    async def open_vrm_editor(self, path: str = ""):
        return await asyncio.to_thread(self._open_editor, path)

    # the button in this plugin's card (Workshop -> Plugins), see ui/editor.html
    @ui_call("open_editor")
    async def ui_open_editor(self, path: str = ""):
        return await asyncio.to_thread(self._open_editor, path)

    @ui_call("ui_lang")
    async def ui_lang(self):
        return {"lang": self._lang()}

    def _open_editor(self, path=""):
        src = _clean_path(path)
        if src and not os.path.isfile(src):
            raise ValueError(self._t("no_file") % path)
        args = [sys.executable, os.path.join(ENGINE, "app.py")] + ([src] if src else [])
        # UTF-8 output and the same import path as this process (numpy, Pillow), whatever Astra's Python is
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                   PYTHONPATH=os.pathsep.join([ENGINE] + [p for p in sys.path if p]))
        log_dir = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "mmd2vrm")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "editor.log")
        try:  # keep the log of an editor that is still open; start over once it grows big
            big = os.path.getsize(log_path) > 2 << 20
        except OSError:
            big = False
        log = open(log_path, "w" if big else "a", encoding="utf-8")
        start = log.tell()
        kw = {"cwd": ENGINE, "env": env, "stdin": subprocess.DEVNULL, "stdout": log, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        try:
            proc = subprocess.Popen(args, **kw)
        finally:
            log.close()
        # a start-up failure (missing module, broken Python) would otherwise be silent
        for _ in range(30):
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        if proc.poll() is not None and proc.returncode != 0:
            try:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    f.seek(start)
                    tail = f.read()[-1500:]
            except OSError:
                tail = ""
            raise RuntimeError("editor failed to start (code %s): %s" % (proc.returncode, tail.strip()))
        return {"ok": True, "opened": src or self._t("no_model")}

    @tool("List the built-in animations that can be saved next to a VRM as .vrma files "
          "(ids for the 'animations' argument of convert_to_vrm).")
    async def list_vrm_animations(self):
        def _list():
            import vrma
            return [{"id": i, "name": a.get("name", i), "group": a.get("group", "")}
                    for i, a in vrma.load_anims().items()]
        return {"animations": await asyncio.to_thread(_list)}


if __name__ == "__main__":
    FbxToVrmClicks().run()
