import csv
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
ASTAP = ROOT / "tools" / "astap" / "astap_cli.exe"
STERNKATALOG = ASTAP.parent
OPENNGC = ROOT / "OpenNGC" / "OpenNGC-master" / "database_files"
FITS_ENDUNGEN = {".fit", ".fits"}
OBJEKTARTEN = {
    "*Ass", "Cl+N", "DrkN", "EmN", "G", "GCl", "GGroup", "GPair", "GTrpl",
    "HII", "Neb", "OCl", "PN", "RfN", "SNR",
}
DEUTSCHE_NAMEN = {
    "NGC1976": "Orionnebel",
    "NGC0224": "Andromedagalaxie",
}


@dataclass(frozen=True)
class KatalogErgebnis:
    namen: list[str]
    meldung: str


def objektname(zeile):
    katalog = re.sub(r"^(NGC|IC)0*(\d+)$", r"\1 \2", zeile["Name"])
    messier = zeile["M"].strip()
    messier = f"M{int(messier)}" if messier.isdigit() else ""
    name = DEUTSCHE_NAMEN.get(zeile["Name"], zeile["Common names"].split(",")[0].strip())
    teile = [teil for teil in (messier, name) if teil]
    bezeichnung = " - ".join(teile) if teile else katalog
    if teile and katalog and katalog not in teile:
        bezeichnung += f" ({katalog})"
    bezeichnung = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", bezeichnung).strip(" .")
    return bezeichnung[:140].rstrip(" .")


@lru_cache(maxsize=1)
def katalog_laden():
    zeilen = []
    for datei in (OPENNGC / "NGC.csv", OPENNGC / "addendum.csv"):
        with datei.open(encoding="utf-8", newline="") as stream:
            for zeile in csv.DictReader(stream, delimiter=";"):
                if zeile["Type"] in OBJEKTARTEN and zeile["RA"] and zeile["Dec"]:
                    zeilen.append(zeile)
    if not zeilen:
        raise ValueError("Der OpenNGC-Katalog enthält keine nutzbaren Himmelsobjekte.")
    koordinaten = SkyCoord(
        [zeile["RA"] for zeile in zeilen],
        [zeile["Dec"] for zeile in zeilen],
        unit=(u.hourangle, u.deg),
        frame="icrs",
    )
    return zeilen, koordinaten


def bildgroesse_und_wcs(pfad):
    if pfad.suffix.lower() not in FITS_ENDUNGEN:
        with Image.open(pfad) as bild:
            return bild.width, bild.height, None
    with fits.open(pfad, memmap=True) as hdus:
        for hdu in hdus:
            header = hdu.header
            breite = int(header.get("NAXIS1", 0))
            hoehe = int(header.get("NAXIS2", 0))
            if breite <= 0 or hoehe <= 0:
                continue
            erforderliche_felder = {"CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2"}
            header_felder = set(header.keys())
            hat_skala = (
                {"CD1_1", "CD1_2", "CD2_1", "CD2_2"} <= header_felder
                or {"CDELT1", "CDELT2"} <= header_felder
            )
            if erforderliche_felder <= header_felder and hat_skala:
                loesung = WCS(header).celestial
                if loesung.has_celestial and abs(np.linalg.det(loesung.pixel_scale_matrix)) > 1e-16:
                    return breite, hoehe, loesung
            return breite, hoehe, None
    raise ValueError(f"FITS-Datei enthält kein zweidimensionales Bild: {pfad}")


def fits_vorschau(pfad):
    with fits.open(pfad, memmap=False) as hdus:
        for hdu in hdus:
            if hdu.data is None or hdu.data.ndim < 2:
                continue
            daten = np.asarray(hdu.data)
            while daten.ndim > 2:
                daten = daten[0]
            schritt_y = max(1, daten.shape[0] // 1024)
            schritt_x = max(1, daten.shape[1] // 1024)
            daten = np.asarray(daten[::schritt_y, ::schritt_x], dtype=np.float64)
            endlich = np.isfinite(daten)
            if not endlich.any():
                raise ValueError("Das FITS-Bild enthält keine gültigen Pixel.")
            dunkel, hell = np.percentile(daten[endlich], [1, 99.5])
            if hell <= dunkel:
                skaliert = np.zeros(daten.shape, dtype=np.uint8)
            else:
                normiert = np.clip((np.nan_to_num(daten, nan=dunkel) - dunkel) / (hell - dunkel), 0, 1)
                skaliert = np.asarray(np.arcsinh(normiert * 10) / np.arcsinh(10) * 255, dtype=np.uint8)
            return Image.fromarray(skaliert).convert("RGB")
    raise ValueError("Die FITS-Datei enthält kein zweidimensionales Bild.")


def wcs_aus_astap(datei):
    werte = {}
    with datei.open(encoding="utf-8", errors="replace") as stream:
        for zeile in stream:
            if "=" in zeile:
                key, wert = zeile.split("=", 1)
                werte[key.strip().upper()] = wert.strip()
    if werte.get("PLTSOLVD") != "T":
        return None
    loesung = WCS(naxis=2)
    loesung.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    loesung.wcs.crval = [float(werte["CRVAL1"]), float(werte["CRVAL2"])]
    loesung.wcs.crpix = [float(werte["CRPIX1"]), float(werte["CRPIX2"])]
    loesung.wcs.cd = [
        [float(werte["CD1_1"]), float(werte["CD1_2"])],
        [float(werte["CD2_1"]), float(werte["CD2_2"])],
    ]
    return loesung


def astap_loesen(pfad, verzeichnis, timeout=180):
    if not ASTAP.is_file() or not any(STERNKATALOG.glob("d80_*.1476")):
        raise FileNotFoundError("ASTAP oder die D80-Sterndatenbank fehlt im Programmordner.")
    eingabe = pfad
    if pfad.suffix.lower() not in FITS_ENDUNGEN | {".jpg", ".jpeg", ".png"}:
        eingabe = verzeichnis / "eingabe.png"
        with Image.open(pfad) as bild:
            ImageOps.exif_transpose(bild).convert("RGB").save(eingabe)
    ausgabe = verzeichnis / "loesung"
    kommando = [
        str(ASTAP), "-f", str(eingabe), "-o", str(ausgabe), "-d", str(STERNKATALOG),
        "-D", "d80", "-r", "180", "-fov", "0", "-z", "0", "-threads", "2",
    ]
    try:
        prozess = subprocess.run(
            kommando, cwd=verzeichnis, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "Sternfeld konnte innerhalb von 3 Minuten nicht bestimmt werden."
    ini = ausgabe.with_suffix(".ini")
    if prozess.returncode in (1, 2):
        return None, "Kein auswertbares Sternfeld gefunden."
    if prozess.returncode != 0:
        raise RuntimeError(f"ASTAP-Fehler (Code {prozess.returncode}): {prozess.stdout.strip()}")
    if not ini.is_file():
        raise RuntimeError("ASTAP meldete Erfolg, hat aber keine Lösung ausgegeben.")
    loesung = wcs_aus_astap(ini)
    if loesung is None:
        return None, "ASTAP konnte das Sternfeld nicht bestimmen."
    return loesung, ""


def objekte_im_bild(loesung, breite, hoehe):
    zeilen, koordinaten = katalog_laden()
    x, y = loesung.world_to_pixel(koordinaten)
    innen = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < breite) & (y >= 0) & (y < hoehe)
    indizes = np.flatnonzero(innen)
    indizes = sorted(
        indizes,
        key=lambda i: math.hypot((x[i] - (breite - 1) / 2) / breite, (y[i] - (hoehe - 1) / 2) / hoehe),
    )
    namen = list(dict.fromkeys(objektname(zeilen[i]) for i in indizes))
    return namen[:50], len(namen)


def katalog_vorschlaege(pfad):
    breite, hoehe, loesung = bildgroesse_und_wcs(pfad)
    meldung = "Vorhandene FITS-Koordinaten verwendet."
    if loesung is None:
        with tempfile.TemporaryDirectory(prefix="fotosortierer-astap-") as verzeichnis:
            loesung, meldung = astap_loesen(pfad, Path(verzeichnis))
    if loesung is None:
        return KatalogErgebnis([], meldung)
    namen, anzahl = objekte_im_bild(loesung, breite, hoehe)
    if anzahl:
        meldung = (
            f"OpenNGC: {anzahl} Objekte im Bild. Die nächsten {len(namen)} werden angeboten; "
            "bitte das tatsächliche Motiv selbst prüfen."
        )
    else:
        meldung = "Sternfeld bestimmt, aber kein OpenNGC-Objekt im Bild gefunden."
    return KatalogErgebnis(namen, meldung)
