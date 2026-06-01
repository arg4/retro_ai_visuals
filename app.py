from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, render_template

from dream import dream_bp
from fill import fill_bp
from seed import seed_bp
from style import style_bp
from translate import translate_bp


def _resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


RESOURCE_ROOT = _resource_root()

app = Flask(
    __name__,
    template_folder=str(RESOURCE_ROOT / "templates"),
    static_folder=str(RESOURCE_ROOT / "static"),
)
app.register_blueprint(dream_bp)
app.register_blueprint(style_bp)
app.register_blueprint(fill_bp)
app.register_blueprint(seed_bp)
app.register_blueprint(translate_bp)


@app.get("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
