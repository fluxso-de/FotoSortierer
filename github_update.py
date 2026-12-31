from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen


REPOSITORY = "fluxso-de/FotoSortierer"
RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
MAX_SETUP_BYTES = 2 * 1024 * 1024 * 1024


class UpdateFehler(Exception):
    pass


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    download_url: str
    sha256: str
    groesse: int


def version_lesen(text):
    match = re.fullmatch(r"v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", text)
    if not match:
        raise UpdateFehler(f"Ungültige Versionsnummer: {text}")
    return tuple(int(teil) for teil in match.groups())


def update_pruefen(aktuelle_version):
    anfrage = Request(RELEASE_API, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "FotoSortierer-Update",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    try:
        with urlopen(anfrage, timeout=20) as antwort:
            daten = antwort.read(4 * 1024 * 1024 + 1)
    except HTTPError as fehler:
        if fehler.code == 404:
            raise UpdateFehler("Kein veröffentlichtes Release gefunden oder Repository nicht verfügbar.") from fehler
        raise UpdateFehler(f"GitHub-Abfrage fehlgeschlagen (HTTP {fehler.code}).") from fehler
    except (URLError, OSError, TimeoutError) as fehler:
        raise UpdateFehler(f"GitHub ist nicht erreichbar: {fehler}") from fehler
    if len(daten) > 4 * 1024 * 1024:
        raise UpdateFehler("Die GitHub-Antwort ist unerwartet groß.")
    try:
        release = json.loads(daten)
        tag = release["tag_name"]
        assets = release["assets"]
        if not isinstance(tag, str) or not isinstance(assets, list):
            raise ValueError("Versionsdaten haben ein ungültiges Format")
        if version_lesen(tag) <= version_lesen(aktuelle_version):
            return None
        passende_assets = [
            asset for asset in assets
            if isinstance(asset, dict) and asset.get("name") == "Setup.exe"
        ]
        if len(passende_assets) != 1:
            raise UpdateFehler("Das neue Release enthält keine eindeutige Setup.exe.")
        asset = passende_assets[0]
        url, digest, groesse = asset["browser_download_url"], asset["digest"], asset["size"]
        erwartet = f"https://github.com/{REPOSITORY}/releases/download/{tag}/Setup.exe"
        if url != erwartet:
            raise UpdateFehler("Die Download-Adresse gehört nicht zum erwarteten Release.")
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
            raise UpdateFehler("Für das Setup fehlt eine gültige GitHub-SHA-256-Prüfsumme.")
        if type(groesse) is not int or not 0 < groesse <= MAX_SETUP_BYTES:
            raise UpdateFehler("Die Größe des Setups ist ungültig.")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as fehler:
        raise UpdateFehler(f"Die GitHub-Antwort ist ungültig: {fehler}") from fehler
    return UpdateInfo(tag.removeprefix("v"), url, digest[7:].lower(), groesse)


class SichereWeiterleitung(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        adresse = urlsplit(newurl)
        if adresse.scheme != "https" or adresse.hostname not in {
            "github.com", "release-assets.githubusercontent.com",
            "objects.githubusercontent.com",
        }:
            raise UpdateFehler("Unsichere Weiterleitung beim Update-Download.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def setup_herunterladen(update, fortschritt):
    anfrage = Request(update.download_url, headers={"User-Agent": "FotoSortierer-Update"})
    datei, name = tempfile.mkstemp(prefix="FotoSortierer-Setup-", suffix=".exe")
    pfad = Path(name)
    vollstaendig = False
    try:
        pruefsumme = hashlib.sha256()
        geladen = 0
        with os.fdopen(datei, "wb") as ziel:
            with build_opener(SichereWeiterleitung()).open(anfrage, timeout=30) as antwort:
                while True:
                    block = antwort.read(1024 * 1024)
                    if not block:
                        break
                    geladen += len(block)
                    if geladen > update.groesse:
                        raise UpdateFehler("Der Download ist größer als von GitHub angegeben.")
                    ziel.write(block)
                    pruefsumme.update(block)
                    fortschritt(geladen, update.groesse)
        if geladen != update.groesse or pruefsumme.hexdigest() != update.sha256:
            raise UpdateFehler("Das Setup ist unvollständig oder die Prüfsumme stimmt nicht.")
        vollstaendig = True
    finally:
        if not vollstaendig:
            pfad.unlink(missing_ok=True)
    return pfad
