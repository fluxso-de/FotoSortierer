from collections import defaultdict
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import filecmp
import hashlib
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageOps, ImageTk
from pillow_heif import register_heif_opener
from sklearn.cluster import AgglomerativeClustering
from transformers import CLIPModel, CLIPProcessor

from astro_katalog import FITS_ENDUNGEN, fits_vorschau, katalog_vorschlaege
from github_update import setup_herunterladen, update_pruefen

register_heif_opener()

ABSTAND_SCHWELLE = 0.28
MINDEST_BILDER_PRO_ORDNER = 2
PROGRAMM_VERSION = "1.3.0"

NAMENS_VORSCHLAEGE = {
    "Aquarium": "a photo of an aquarium with fish and water plants",
    "Fische": "a close-up photo of fish underwater",
    "Personen": "a photo of people, family or friends",
    "Portraet": "a close-up portrait or selfie of a person",
    "Landschaft": "a photo of mountains, forest, lake or nature landscape",
    "Strand_Meer": "a photo of the ocean, beach or coast",
    "Sonnenuntergang": "a photo of a sunset, sunrise or dramatic sky",
    "Schnee_Winter": "a photo of snow and winter scenery",
    "Stadt_Architektur": "a photo of buildings, streets or a city",
    "Garten_Pflanzen": "a photo of garden flowers, plants or trees",
    "Haustiere": "a photo of a dog, cat or pet",
    "Wildtiere": "a photo of birds or wild animals outdoors",
    "Essen_Trinken": "a photo of food, meals or drinks",
    "Fahrzeuge": "a photo of a car, motorcycle or bicycle",
    "Technik_Werkstatt": "a photo of electronics, tools, cables or DIY work",
    "Wohnung_Einrichtung": "a photo of a room, furniture or home interior",
    "Dokumente_Text": "a photo of a document, receipt, invoice or screenshot",
    "Veranstaltung": "a photo of a concert, party or celebration",
}

ASTRO_MOTIVE = {
    "Mond": "an astrophotograph through a telescope of the Moon and its craters",
    "Sonne": "an astrophotograph through a solar telescope of the Sun with sunspots",
    "Orionnebel": "a deep sky astrophotograph of the Orion Nebula M42",
    "Andromedagalaxie": "a deep sky astrophotograph of the Andromeda Galaxy M31",
    "Milchstraße": "an astrophotograph of the Milky Way galaxy in the night sky",
    "Sterne": "an astrophotograph of stars and star clusters in the night sky",
    "Planeten": "a telescope astrophotograph of a planet such as Jupiter or Saturn",
}

DATEIENDUNGEN = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
RAW_DATEIENDUNGEN = {
    ".nef", ".nrw", ".cr2", ".cr3", ".arw", ".dng",
    ".raf", ".orf", ".rw2", ".pef", ".srw",
} | FITS_ENDUNGEN
JPG_DATEIENDUNGEN = {".jpg", ".jpeg"}
EINZELINSTANZ_NAME = r"Global\FotoSortierer_EE78BC33_7B65_4AD9_8EA3_D07F960ABA54"


@contextmanager
def einzelinstanz_sperre(name=EINZELINSTANZ_NAME):
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, False, name)
    fehlercode = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(fehlercode)
    try:
        yield fehlercode != 183
    finally:
        if not kernel32.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def eindeutiger_zielpfad(ordner: Path, dateiname: str) -> Path:
    ziel = ordner / dateiname
    zaehler = 1
    while ziel.exists():
        ziel = ordner / f"{Path(dateiname).stem}_{zaehler}{Path(dateiname).suffix}"
        zaehler += 1
    return ziel


def bilder_finden(quelle: Path, ziel: Path, endungen=DATEIENDUNGEN) -> list[Path]:
    dateien = []

    def fehler_melden(fehler):
        raise fehler

    for verzeichnis, unterordner, dateinamen in os.walk(quelle, onerror=fehler_melden):
        aktueller_ordner = Path(verzeichnis)
        unterordner[:] = [
            name for name in unterordner
            if (aktueller_ordner / name).resolve() != ziel
            and not (aktueller_ordner / name).is_symlink()
        ]
        dateien.extend(
            aktueller_ordner / name for name in dateinamen
            if Path(name).suffix.lower() in endungen
            and not (aktueller_ordner / name).is_symlink()
        )
    return sorted(dateien)


@dataclass
class SortierErgebnis:
    kopiert: int
    ordner: int
    duplikate: int
    fehler: list[str]
    raw_kopiert: int = 0
    raw_duplikate: int = 0
    ersetzt: int = 0
    raw_ersetzt: int = 0


class SortierungAbgebrochen(Exception):
    pass


def datei_hash(pfad: Path) -> bytes:
    with pfad.open("rb") as datei:
        return hashlib.file_digest(datei, "sha256").digest()


def archivordner_pruefen(ordner: Path, ziel: Path):
    if not ordner.resolve().is_relative_to(ziel):
        raise ValueError(f"Der Zielordner liegt außerhalb des Archivs: {ordner}")


def ordnername_gueltig(name: str) -> bool:
    ungueltig = '<>:"/\\|?*'
    reserviert = {"CON", "PRN", "AUX", "NUL"} | {
        f"{praefix}{nummer}" for praefix in ("COM", "LPT") for nummer in range(1, 10)
    }
    return bool(
        name and name not in {".", ".."}
        and name.rstrip(" .") == name
        and not any(zeichen in ungueltig or ord(zeichen) < 32 for zeichen in name)
        and name.split(".", 1)[0].upper() not in reserviert
    )


def dateiname_pruefen(dateiname: str, original: Path) -> str:
    if not ordnername_gueltig(dateiname) or Path(dateiname).suffix.casefold() != original.suffix.casefold():
        raise ValueError(f"Bitte einen gültigen Dateinamen mit der Endung {original.suffix} eingeben.")
    return dateiname


def archivdatei_ersetzen(quelle: Path, archivdatei: Path, ziel: Path):
    if archivdatei.is_symlink() or not archivdatei.resolve(strict=True).is_relative_to(ziel):
        raise ValueError("Die zu ersetzende Datei liegt nicht sicher im Archiv.")
    datei, temporaer = tempfile.mkstemp(prefix=".fotosortierer-", dir=archivdatei.parent)
    os.close(datei)
    try:
        shutil.copy2(quelle, temporaer)
        filecmp.clear_cache()
        if (
            archivdatei.is_symlink()
            or not filecmp.cmp(temporaer, archivdatei, shallow=False)
            or not filecmp.cmp(temporaer, quelle, shallow=False)
        ):
            raise ValueError(f"Die Archivdatei hat sich geändert und wurde nicht ersetzt: {archivdatei}")
        os.replace(temporaer, archivdatei)
    finally:
        if os.path.exists(temporaer):
            os.unlink(temporaer)


def duplikat_waehlen(entscheidung, quelle, duplikat, ziel):
    im_archiv = duplikat.is_relative_to(ziel)
    aktion, name = entscheidung(quelle, duplikat, im_archiv)
    if aktion == "umbenennen":
        return aktion, dateiname_pruefen(name, quelle)
    if aktion == "ersetzen":
        if not im_archiv:
            raise ValueError("Nur vorhandene Archivdateien dürfen ersetzt werden.")
        archivdatei_ersetzen(quelle, duplikat, ziel)
        return aktion, ""
    if aktion != "ueberspringen":
        raise ValueError(f"Unbekannte Duplikat-Aktion: {aktion}")
    return aktion, ""


def bild_vektor(pfad, processor, model, device):
    with Image.open(pfad) as img:
        bild = ImageOps.exif_transpose(img).convert("RGB")
    inputs = processor(images=bild, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = model.get_image_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat[0].cpu().numpy()


def raw_partner_finden(raw_dateien, jpg_dateien):
    jpg_nach_name = defaultdict(list)
    for pfad in jpg_dateien:
        if pfad.suffix.lower() in JPG_DATEIENDUNGEN:
            jpg_nach_name[(pfad.parent, pfad.stem.casefold())].append(pfad)
    return {
        pfad: jpg_nach_name[(pfad.parent, pfad.stem.casefold())]
        for pfad in raw_dateien
    }


def eindeutiger_bildpfad(ordner, bildpfad, ziel, raw_endungen):
    zaehler = 0
    raw_ordner = ziel / "raw" / ordner.relative_to(ziel)
    while True:
        suffix = f"_{zaehler}" if zaehler else ""
        kandidat = ordner / f"{bildpfad.stem}{suffix}{bildpfad.suffix}"
        if not kandidat.exists() and all(
            not (raw_ordner / f"{kandidat.stem}{endung}").exists()
            for endung in raw_endungen
        ):
            return kandidat
        zaehler += 1


def astro_motiv_waehlen(pfad, vorschlag, astro_entscheidung, fortschritt, fehler):
    katalog_namen = []
    if vorschlag in {"Mond", "Sonne", "Planeten"} and pfad.suffix.lower() not in FITS_ENDUNGEN:
        meldung = "Mond, Sonne und Planeten sind nicht im OpenNGC-Deep-Sky-Katalog enthalten."
    else:
        fortschritt("Bestimme Sternfeld lokal mit ASTAP und OpenNGC ...", 0, 1)
        try:
            katalog = katalog_vorschlaege(pfad)
            katalog_namen = katalog.namen
            meldung = katalog.meldung
        except (OSError, ValueError, RuntimeError) as problem:
            meldung = f"OpenNGC-Bestimmung fehlgeschlagen: {problem}"
            fehler.append(f"{pfad}: {meldung}")
    motiv = astro_entscheidung(pfad, vorschlag, katalog_namen, meldung)
    if motiv is not None and not ordnername_gueltig(motiv):
        raise ValueError(f"Ungültiger Astro-Ordnername: {motiv}")
    return motiv


def raw_sortieren(raw_dateien, jpg_dateien, bildziele, ziel, fortschritt, ergebnis, verwendete_ordner, entscheidung, astro_entscheidung):
    if not raw_dateien:
        return
    raw_wurzel = ziel / "raw"
    archivordner_pruefen(raw_wurzel, ziel)
    archiv_raw = bilder_finden(raw_wurzel, raw_wurzel, RAW_DATEIENDUNGEN) if raw_wurzel.is_dir() else []
    raw_hashes = defaultdict(list)
    for nummer, pfad in enumerate(archiv_raw, 1):
        fortschritt(f"Prüfe RAW im Archiv {nummer} von {len(archiv_raw)} ...", nummer, len(archiv_raw))
        raw_hashes[datei_hash(pfad)].append(pfad)

    raw_partner = raw_partner_finden(raw_dateien, jpg_dateien)

    for nummer, pfad in enumerate(raw_dateien, 1):
        fortschritt(f"Prüfe und kopiere RAW {nummer} von {len(raw_dateien)} ...", nummer, len(raw_dateien))
        try:
            fingerabdruck = datei_hash(pfad)
            duplikat = next(
                (vorhanden for vorhanden in raw_hashes[fingerabdruck] if filecmp.cmp(pfad, vorhanden, shallow=False)),
                None,
            )
        except OSError as fehler:
            ergebnis.fehler.append(f"RAW-Datei {pfad}: {fehler}")
            continue
        wunschname = None
        if duplikat is not None:
            aktion, name = duplikat_waehlen(entscheidung, pfad, duplikat, ziel)
            if aktion == "ueberspringen":
                ergebnis.raw_duplikate += 1
                continue
            if aktion == "ersetzen":
                ergebnis.raw_ersetzt += 1
                continue
            wunschname = name

        kandidaten = raw_partner[pfad]
        if len(kandidaten) == 1 and kandidaten[0] in bildziele:
            bildziel = bildziele[kandidaten[0]]
            ordner = raw_wurzel / bildziel.parent.relative_to(ziel)
            dateiname = bildziel.stem + pfad.suffix
        elif pfad.suffix.lower() in FITS_ENDUNGEN:
            motiv = astro_motiv_waehlen(pfad, "Unbekannt", astro_entscheidung, fortschritt, ergebnis.fehler)
            ordner = raw_wurzel / "Astro" / motiv if motiv is not None else raw_wurzel / "Ohne"
            dateiname = pfad.name
            if kandidaten:
                ergebnis.fehler.append(f"FITS-Datei {pfad}: JPG-Zuordnung nicht möglich; FITS wurde separat geprüft.")
        else:
            ordner = raw_wurzel / "Ohne"
            dateiname = pfad.name
            if kandidaten:
                ergebnis.fehler.append(
                    f"RAW-Datei {pfad}: JPG-Zuordnung nicht eindeutig oder JPG konnte nicht verarbeitet werden; in raw\\Ohne abgelegt."
                )
        if wunschname is not None:
            dateiname = wunschname

        archivordner_pruefen(ordner, ziel)
        ordner.mkdir(parents=True, exist_ok=True)
        zielpfad = eindeutiger_zielpfad(ordner, dateiname)
        if kandidaten and zielpfad.name != dateiname:
            ergebnis.fehler.append(f"RAW-Datei {pfad}: Wegen eines Namenskonflikts als {zielpfad.name} gespeichert.")
        shutil.copy2(pfad, zielpfad)
        raw_hashes[fingerabdruck].append(zielpfad)
        ergebnis.raw_kopiert += 1
        verwendete_ordner.add(ordner)


def sortiere_bilder(quelle: Path, ziel: Path, fortschritt, entscheidung=None, astro_entscheidung=None):
    quelle = quelle.resolve(strict=True)
    ziel = ziel.resolve(strict=True)
    if not quelle.is_dir() or not ziel.is_dir():
        raise ValueError("Quelle und Ziel müssen vorhandene Ordner sein.")
    if quelle == ziel or quelle.is_relative_to(ziel):
        raise ValueError("Quelle und Ziel müssen verschieden sein; das Ziel darf kein übergeordneter Ordner der Quelle sein.")
    if entscheidung is None:
        entscheidung = lambda quelle, duplikat, im_archiv: ("ueberspringen", "")
    if astro_entscheidung is None:
        astro_entscheidung = lambda pfad, vorschlag, namen, meldung: "Unbekannt"

    duplikat_abfrage = entscheidung
    ordner_ohne_duplikatabfrage = set()

    def entscheidung(quelldatei, duplikat, im_archiv):
        ordner = quelldatei.parent
        if ordner in ordner_ohne_duplikatabfrage:
            return "ueberspringen", ""
        aktion, name = duplikat_abfrage(quelldatei, duplikat, im_archiv)
        if aktion == "ordner_ueberspringen":
            ordner_ohne_duplikatabfrage.add(ordner)
            return "ueberspringen", ""
        return aktion, name

    fortschritt("Suche Bilder ...", 0, 1)
    dateien = bilder_finden(quelle, ziel)
    raw_dateien = bilder_finden(quelle, ziel, RAW_DATEIENDUNGEN)
    if not dateien and not raw_dateien:
        raise ValueError("Im Quellordner wurden keine unterstützten Bilder gefunden.")

    ergebnis = SortierErgebnis(0, 0, 0, [])
    verwendete_ordner = set()
    if not dateien:
        raw_sortieren(raw_dateien, dateien, {}, ziel, fortschritt, ergebnis, verwendete_ordner, entscheidung, astro_entscheidung)
        ergebnis.ordner = len(verwendete_ordner)
        return ergebnis

    archivdateien = bilder_finden(ziel, ziel / "raw")
    hashes = defaultdict(list)
    for nummer, pfad in enumerate(archivdateien, 1):
        fortschritt(f"Prüfe Archivbild {nummer} von {len(archivdateien)} auf Duplikate ...", nummer, len(archivdateien))
        hashes[datei_hash(pfad)].append(pfad)

    fortschritt("KI-Modell wird geladen. Beim ersten Start ist ein Download erforderlich ...", 0, len(dateien))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modell_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(modell_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(modell_name)

    archivmittel = {}
    fehlerhafte_dateien = []
    themendateien = []
    for pfad in archivdateien:
        teile = pfad.relative_to(ziel).parts
        if len(teile) > 1 and teile[0].casefold() != "ohne":
            themendateien.append((pfad.parent, pfad))
    for nummer, (ordner, pfad) in enumerate(themendateien, 1):
        fortschritt(f"Analysiere Archivbild {nummer} von {len(themendateien)} ...", nummer, len(themendateien))
        try:
            vektor = bild_vektor(pfad, processor, model, device)
        except (OSError, ValueError, Image.DecompressionBombError) as fehler:
            fehlerhafte_dateien.append(f"Archivbild {pfad}: {fehler}")
            continue
        summe, anzahl = archivmittel.get(ordner, (np.zeros_like(vektor), 0))
        archivmittel[ordner] = (summe + vektor, anzahl + 1)

    gueltige_pfade = []
    vektoren = []
    duplikate = 0
    doppelte_bilder = {}
    bildziele = {}
    umbenannte_bilder = {}
    feste_ordner = {}

    for nummer, pfad in enumerate(dateien, 1):
        fortschritt(f"Prüfe und analysiere Bild {nummer} von {len(dateien)} ...", nummer, len(dateien))
        try:
            fingerabdruck = datei_hash(pfad)
            duplikat = next(
                (vorhanden for vorhanden in hashes[fingerabdruck] if filecmp.cmp(pfad, vorhanden, shallow=False)),
                None,
            )
            if duplikat is not None:
                aktion, name = duplikat_waehlen(entscheidung, pfad, duplikat, ziel)
                if aktion in {"ueberspringen", "ersetzen"}:
                    if aktion == "ueberspringen":
                        duplikate += 1
                    else:
                        ergebnis.ersetzt += 1
                    doppelte_bilder[pfad] = duplikat
                    continue
                umbenannte_bilder[pfad] = name
                if duplikat.is_relative_to(ziel):
                    feste_ordner[pfad] = duplikat.parent
            vektor = bild_vektor(pfad, processor, model, device)
        except (OSError, ValueError, Image.DecompressionBombError) as fehler:
            fehlerhafte_dateien.append(f"Quellbild {pfad}: {fehler}")
            continue

        gueltige_pfade.append(pfad)
        vektoren.append(vektor)
        hashes[fingerabdruck].append(pfad)

    if not gueltige_pfade:
        if not duplikate and not ergebnis.ersetzt and not raw_dateien:
            raise ValueError("Keines der gefundenen Bilder konnte geöffnet werden.\n" + "\n".join(fehlerhafte_dateien[:10]))
        for pfad, duplikat in doppelte_bilder.items():
            if duplikat.is_relative_to(ziel):
                bildziele[pfad] = duplikat
        ergebnis.duplikate = duplikate
        ergebnis.fehler = fehlerhafte_dateien
        raw_sortieren(raw_dateien, dateien, bildziele, ziel, fortschritt, ergebnis, verwendete_ordner, entscheidung, astro_entscheidung)
        ergebnis.ordner = len(verwendete_ordner)
        return ergebnis

    fortschritt("Prüfe mögliche Astro-Motive ...", 0, len(gueltige_pfade))
    matrix = np.vstack(vektoren)

    namen = list(NAMENS_VORSCHLAEGE)
    astro_namen = list(ASTRO_MOTIVE)
    text_inputs = processor(
        text=list(NAMENS_VORSCHLAEGE.values()) + list(ASTRO_MOTIVE.values()),
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.no_grad():
        text_feats = model.get_text_features(**text_inputs)
        text_feats = (text_feats / text_feats.norm(dim=-1, keepdim=True)).cpu().numpy()
    astro_feats = text_feats[len(namen):]
    text_feats = text_feats[:len(namen)]

    for idx, (pfad, vektor) in enumerate(zip(gueltige_pfade, matrix)):
        if pfad in feste_ordner:
            continue
        astro_aehnlichkeiten = astro_feats @ vektor
        astro_idx = int(np.argmax(astro_aehnlichkeiten))
        normal_score = float(np.max(text_feats @ vektor))
        astro_score = float(astro_aehnlichkeiten[astro_idx])
        if astro_score > max(0.18, normal_score + 0.02):
            fortschritt(f"Astro-Motiv prüfen: Bild {idx + 1} von {len(gueltige_pfade)} ...", idx + 1, len(gueltige_pfade))
            motiv = astro_motiv_waehlen(pfad, astro_namen[astro_idx], astro_entscheidung, fortschritt, fehlerhafte_dateien)
            if motiv is not None:
                feste_ordner[pfad] = ziel / "Astro" / motiv

    fortschritt("Gruppiere ähnliche Bilder ...", len(dateien), len(dateien))
    freie_indizes = [idx for idx, pfad in enumerate(gueltige_pfade) if pfad not in feste_ordner]
    gruppen = defaultdict(list)
    if len(freie_indizes) == 1:
        gruppen[0].append(freie_indizes[0])
    elif len(freie_indizes) > 1:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=ABSTAND_SCHWELLE,
        )
        labels = clustering.fit_predict(matrix[freie_indizes])
        for idx, label in zip(freie_indizes, labels):
            gruppen[int(label)].append(idx)
    gruppen_liste = list(gruppen.values()) + [
        [idx] for idx, pfad in enumerate(gueltige_pfade) if pfad in feste_ordner
    ]

    kopiert = 0
    raw_endungen_nach_bild = defaultdict(list)
    for raw_pfad, kandidaten in raw_partner_finden(raw_dateien, dateien).items():
        if len(kandidaten) == 1:
            bildpfad = kandidaten[0]
            duplikat = doppelte_bilder.get(bildpfad)
            if duplikat is not None and not duplikat.is_relative_to(ziel):
                bildpfad = duplikat
            raw_endungen_nach_bild[bildpfad].append(raw_pfad.suffix)
    sortierte_gruppen = sorted(gruppen_liste, key=len, reverse=True)
    for indizes in sortierte_gruppen:
        zentrum = matrix[indizes].mean(axis=0)
        passende_ordner = [
            (float(1 - zentrum @ (summe / anzahl)), ordner)
            for ordner, (summe, anzahl) in archivmittel.items()
        ]
        abstand, passend = min(passende_ordner, default=(float("inf"), None))
        if len(indizes) == 1 and gueltige_pfade[indizes[0]] in feste_ordner:
            ordner = feste_ordner[gueltige_pfade[indizes[0]]]
        elif passend is not None and abstand < ABSTAND_SCHWELLE:
            ordner = passend
        elif len(indizes) < MINDEST_BILDER_PRO_ORDNER:
            ordner = ziel / "Ohne"
        else:
            aehnlichkeiten = text_feats @ (zentrum / np.linalg.norm(zentrum))
            basis_name = namen[int(np.argmax(aehnlichkeiten))]
            ordner = ziel / basis_name
            zaehler = 2
            while ordner.exists():
                ordner = ziel / f"{basis_name}_{zaehler}"
                zaehler += 1

        for idx in indizes:
            bildpfad = gueltige_pfade[idx]
            bildordner = feste_ordner.get(bildpfad, ordner)
            archivordner_pruefen(bildordner, ziel)
            bildordner.mkdir(parents=True, exist_ok=True)
            bildname = Path(umbenannte_bilder.get(bildpfad, bildpfad.name))
            zielpfad = eindeutiger_bildpfad(bildordner, bildname, ziel, raw_endungen_nach_bild[bildpfad])
            fortschritt(f"Kopiere Bild {kopiert + 1} von {len(gueltige_pfade)} ...", kopiert, len(gueltige_pfade))
            shutil.copy2(bildpfad, zielpfad)
            kopiert += 1
            bildziele[bildpfad] = zielpfad
            verwendete_ordner.add(bildordner)
            if bildordner.name.casefold() != "ohne":
                summe, anzahl = archivmittel.get(bildordner, (np.zeros_like(zentrum), 0))
                archivmittel[bildordner] = (summe + matrix[idx], anzahl + 1)

    for pfad, duplikat in doppelte_bilder.items():
        if duplikat.is_relative_to(ziel):
            bildziele[pfad] = duplikat
        elif duplikat in bildziele:
            bildziele[pfad] = bildziele[duplikat]

    ergebnis.kopiert = kopiert
    ergebnis.duplikate = duplikate
    ergebnis.fehler = fehlerhafte_dateien
    raw_sortieren(raw_dateien, dateien, bildziele, ziel, fortschritt, ergebnis, verwendete_ordner, entscheidung, astro_entscheidung)
    ergebnis.ordner = len(verwendete_ordner)
    return ergebnis

class FotoSortierer:
    def __init__(self, fenster: tk.Tk):
        self.fenster = fenster
        self.fenster.title(f"Foto-Themen-Sortierer - Version {PROGRAMM_VERSION}")
        self.fenster.geometry("700x470")
        self.fenster.minsize(580, 450)
        self.quelle = tk.StringVar()
        self.ziel = tk.StringVar()
        self.status = tk.StringVar(value="Bitte Quell- und Zielordner auswählen.")
        self.zaehler = tk.StringVar(value="")
        self.alle_duplikate_ueberspringen = tk.BooleanVar(value=False)
        self.nachrichten = Queue()
        self.abbruch_event = threading.Event()
        self.laeuft = False
        self.update_laeuft = False

        self.rahmen = ttk.Frame(fenster, padding=24)
        self.rahmen.pack(fill="both", expand=True)
        rahmen = self.rahmen
        ttk.Label(rahmen, text="Fotos nach Themen sortieren", font=("Segoe UI", 18, "bold")).pack(pady=(0, 8))
        ttk.Label(rahmen, text="Die Originalbilder bleiben im Quellordner erhalten.").pack(pady=(0, 18))

        auswahl = ttk.Frame(rahmen)
        auswahl.pack(fill="both", expand=True)
        auswahl.columnconfigure((0, 1), weight=1, uniform="ordner")
        self.ordnerfelder = []
        for spalte, (titel, wert) in enumerate((("Von", self.quelle), ("Nach", self.ziel))):
            feld = ttk.Frame(auswahl, padding=8)
            feld.grid(row=0, column=spalte, sticky="nsew")
            ttk.Label(feld, text=titel, font=("Segoe UI", 13, "bold")).pack()
            symbol = tk.Canvas(feld, width=86, height=65, highlightthickness=0, cursor="hand2")
            symbol.create_polygon(5, 13, 33, 13, 40, 20, 80, 20, 80, 58, 5, 58,
                                  fill="#e5aa3a", outline="#ac7620", width=2)
            symbol.create_polygon(5, 25, 82, 25, 76, 58, 5, 58,
                                  fill="#ffce65", outline="#ac7620", width=2)
            symbol.pack(pady=5)
            symbol.bind("<Button-1>", lambda event, v=wert: self.ordner_auswaehlen(v))
            taste = ttk.Button(feld, text="Ordner auswählen", command=lambda v=wert: self.ordner_auswaehlen(v))
            taste.pack()
            ttk.Label(feld, textvariable=wert, wraplength=275, justify="center").pack(fill="x", pady=6)
            self.ordnerfelder.append((symbol, taste))

        self.duplikat_option = ttk.Checkbutton(
            rahmen, text="Identische Duplikate automatisch überspringen",
            variable=self.alle_duplikate_ueberspringen,
        )
        self.duplikat_option.pack(pady=(4, 0))
        aktionen = ttk.Frame(rahmen)
        aktionen.pack(pady=(8, 8))
        self.starttaste = ttk.Button(aktionen, text="Start", command=self.starten)
        self.starttaste.pack(side="left", padx=4)
        self.abbruchtaste = ttk.Button(aktionen, text="Abbrechen", command=self.abbrechen, state="disabled")
        self.abbruchtaste.pack(side="left", padx=4)
        self.update_taste = ttk.Button(aktionen, text="Nach Updates suchen", command=self.update_starten)
        self.update_taste.pack(side="left", padx=4)
        self.balken = ttk.Progressbar(rahmen, mode="determinate")
        self.balken.pack(fill="x")
        ttk.Label(rahmen, textvariable=self.status, wraplength=630).pack(pady=(8, 0))
        ttk.Label(rahmen, textvariable=self.zaehler, font=("Segoe UI", 10, "bold")).pack(pady=(4, 0))

        self.ergebnis_rahmen = ttk.Frame(fenster, padding=24)
        ttk.Label(self.ergebnis_rahmen, text="Sortierung abgeschlossen", font=("Segoe UI", 18, "bold")).pack(pady=(0, 20))
        self.ergebnis_text = tk.StringVar()
        ttk.Label(self.ergebnis_rahmen, textvariable=self.ergebnis_text, justify="center",
                  font=("Segoe UI", 12), wraplength=630).pack(pady=(0, 10))
        self.fehler_text = tk.Text(self.ergebnis_rahmen, height=6, wrap="word")
        self.ergebnis_tasten = ttk.Frame(self.ergebnis_rahmen)
        self.ergebnis_tasten.pack(side="bottom", pady=(16, 0))
        ttk.Button(self.ergebnis_tasten, text="Ende", command=self.schliessen).pack(side="left", padx=8)
        ttk.Button(self.ergebnis_tasten, text="Weiterer Ordner", command=self.neuer_durchlauf).pack(side="left", padx=8)
        self.fenster.protocol("WM_DELETE_WINDOW", self.schliessen)
        self.fenster.after(100, self.nachrichten_verarbeiten)

    def ordner_auswaehlen(self, wert):
        if self.laeuft or self.update_laeuft:
            return
        ordner = filedialog.askdirectory(parent=self.fenster, title="Ordner auswählen", mustexist=True)
        if ordner:
            wert.set(ordner)

    def starten(self):
        if not self.quelle.get() or not self.ziel.get():
            messagebox.showwarning("Ordner fehlen", "Bitte Quelle und Ziel auswählen.", parent=self.fenster)
            return
        quelle, ziel = Path(self.quelle.get()), Path(self.ziel.get())
        alle_duplikate_ueberspringen = self.alle_duplikate_ueberspringen.get()
        self.abbruch_event.clear()
        self.laeuft = True
        self.starttaste.config(state="disabled")
        self.abbruchtaste.config(state="normal")
        self.duplikat_option.config(state="disabled")
        self.update_taste.config(state="disabled")
        for _, taste in self.ordnerfelder:
            taste.config(state="disabled")
        self.status.set("Sortierung wird vorbereitet ...")
        self.zaehler.set("")
        self.balken["value"] = 0
        threading.Thread(target=self.ausfuehren, args=(quelle, ziel, alle_duplikate_ueberspringen), daemon=True).start()

    def abbrechen(self):
        if self.laeuft or self.update_laeuft:
            self.abbruch_event.set()
            self.abbruchtaste.config(state="disabled")
            self.status.set("Abbruch angefordert. Der aktuelle Arbeitsschritt wird noch beendet ...")

    def update_starten(self):
        if self.laeuft or self.update_laeuft:
            return
        self.abbruch_event.clear()
        self.update_laeuft = True
        self.starttaste.config(state="disabled")
        self.update_taste.config(state="disabled")
        self.abbruchtaste.config(state="normal")
        self.status.set("Suche auf GitHub nach Updates ...")
        self.zaehler.set("")
        threading.Thread(target=self.update_suchen, daemon=True).start()

    def update_suchen(self):
        try:
            ergebnis = update_pruefen(PROGRAMM_VERSION)
            if self.abbruch_event.is_set():
                raise SortierungAbgebrochen()
        except SortierungAbgebrochen:
            self.nachrichten.put(("update_abgebrochen", None))
        except Exception as fehler:
            self.nachrichten.put(("update_fehler", str(fehler)))
        else:
            self.nachrichten.put(("update_ergebnis", ergebnis))

    def update_laden(self, update):
        def melden(wert, maximum):
            if self.abbruch_event.is_set():
                raise SortierungAbgebrochen()
            self.nachrichten.put(("update_fortschritt", (wert, maximum)))

        try:
            pfad = setup_herunterladen(update, melden)
            if self.abbruch_event.is_set():
                pfad.unlink()
                raise SortierungAbgebrochen()
        except SortierungAbgebrochen:
            self.nachrichten.put(("update_abgebrochen", None))
        except Exception as fehler:
            self.nachrichten.put(("update_fehler", str(fehler)))
        else:
            self.nachrichten.put(("update_geladen", pfad))

    def update_beenden(self):
        self.update_laeuft = False
        self.starttaste.config(state="normal")
        self.update_taste.config(state="normal")
        self.abbruchtaste.config(state="disabled")

    def ausfuehren(self, quelle, ziel, alle_duplikate_ueberspringen=False):
        def abbruch_pruefen():
            if self.abbruch_event.is_set():
                raise SortierungAbgebrochen()

        def melden(text, wert, maximum):
            abbruch_pruefen()
            self.nachrichten.put(("fortschritt", (text, wert, maximum)))

        def entscheiden(quellbild, vorhanden, im_archiv):
            abbruch_pruefen()
            if alle_duplikate_ueberspringen:
                return "ueberspringen", ""
            antwort = Queue(maxsize=1)
            self.nachrichten.put(("duplikat", (quellbild, vorhanden, im_archiv, ziel, antwort)))
            aktion, name = antwort.get()
            abbruch_pruefen()
            if aktion == "fehler":
                raise RuntimeError(name)
            return aktion, name

        def astro_entscheiden(bild, vorschlag, katalog_namen, meldung):
            abbruch_pruefen()
            antwort = Queue(maxsize=1)
            self.nachrichten.put(("astro", (bild, vorschlag, katalog_namen, meldung, ziel, antwort)))
            status, motiv = antwort.get()
            abbruch_pruefen()
            if status == "fehler":
                raise RuntimeError(motiv)
            return motiv

        try:
            abbruch_pruefen()
            ergebnis = sortiere_bilder(quelle, ziel, melden, entscheiden, astro_entscheiden)
            abbruch_pruefen()
        except SortierungAbgebrochen:
            self.nachrichten.put(("abgebrochen", None))
        except Exception as fehler:
            self.nachrichten.put(("fehler", str(fehler)))
        else:
            self.nachrichten.put(("fertig", ergebnis))

    def vorschau_anzeigen(self, feld, datei, ziel, dialog):
        vorschau = datei
        try:
            if datei.suffix.lower() in FITS_ENDUNGEN:
                miniatur = fits_vorschau(datei)
            elif datei.suffix.lower() in RAW_DATEIENDUNGEN:
                vorschau_ordner = datei.parent
                raw_wurzel = ziel / "raw"
                if datei.is_relative_to(raw_wurzel):
                    vorschau_ordner = ziel / datei.parent.relative_to(raw_wurzel)
                partner = [
                    p for p in vorschau_ordner.iterdir()
                    if p.is_file() and p.suffix.lower() in JPG_DATEIENDUNGEN
                    and p.stem.casefold() == datei.stem.casefold()
                ]
                vorschau = partner[0] if len(partner) == 1 else None
                if vorschau is None:
                    raise ValueError("Kein passendes JPG gefunden")
                with Image.open(vorschau) as bild:
                    miniatur = ImageOps.exif_transpose(bild).convert("RGB")
            else:
                with Image.open(vorschau) as bild:
                    miniatur = ImageOps.exif_transpose(bild).convert("RGB")
            miniatur.thumbnail((260, 160))
            foto = ImageTk.PhotoImage(miniatur, master=dialog)
            ttk.Label(feld, image=foto).pack(pady=5)
            return foto
        except (OSError, ValueError, Image.DecompressionBombError) as fehler:
            ttk.Label(feld, text=f"Keine Vorschau verfügbar:\n{fehler}", wraplength=260).pack(pady=5)
            return None

    def duplikat_dialog(self, quelle, vorhanden, im_archiv, ziel):
        dialog = tk.Toplevel(self.fenster)
        dialog.title("Identisches Bild gefunden")
        dialog.transient(self.fenster)
        dialog.resizable(False, False)
        rahmen = ttk.Frame(dialog, padding=16)
        rahmen.pack(fill="both", expand=True)
        ttk.Label(rahmen, text="Identische Dateien gefunden", font=("Segoe UI", 13, "bold")).pack(pady=(0, 10))
        vorschauen = ttk.Frame(rahmen)
        vorschauen.pack(fill="x")
        bilder = []

        for spalte, (titel, datei) in enumerate((("Quelle", quelle), ("Archiv" if im_archiv else "Bereits gefunden", vorhanden))):
            feld = ttk.Frame(vorschauen, padding=6)
            feld.grid(row=0, column=spalte, sticky="n")
            ttk.Label(feld, text=titel, font=("Segoe UI", 10, "bold")).pack()
            bilder.append(self.vorschau_anzeigen(feld, datei, ziel, dialog))
            ttk.Label(feld, text=str(datei), wraplength=260, justify="center").pack()

        ttk.Label(
            rahmen,
            text="Ordner überspringen gilt nur für weitere identische Dateien in diesem Quellordner; "
                 "andere Dateien werden normal verarbeitet. Unterordner werden separat behandelt.",
            wraplength=560, justify="center",
        ).pack(pady=(10, 0))
        ttk.Label(rahmen, text="Neuer Dateiname für eine Kopie:").pack(pady=(12, 0))
        dateiname = tk.StringVar(value=f"{quelle.stem}_kopie{quelle.suffix}")
        ttk.Entry(rahmen, textvariable=dateiname, width=48).pack(pady=(4, 10))
        tasten = ttk.Frame(rahmen)
        tasten.pack()
        ergebnis = [("ueberspringen", "")]

        def beenden(aktion, name=""):
            ergebnis[0] = (aktion, name)
            dialog.destroy()

        def kopie():
            try:
                name = dateiname_pruefen(dateiname.get(), quelle)
            except ValueError as fehler:
                messagebox.showwarning("Ungültiger Dateiname", str(fehler), parent=dialog)
                return
            beenden("umbenennen", name)

        def ersetzen():
            if messagebox.askyesno(
                "Archivdatei ersetzen?",
                f"Diese Archivdatei löschen und durch die Quelldatei ersetzen?\n\n{vorhanden}\n\nDie Quelldatei bleibt erhalten.",
                icon="warning", default="no", parent=dialog,
            ):
                beenden("ersetzen")

        def abbrechen():
            self.abbrechen()
            beenden("abbruch")

        ttk.Button(tasten, text="Überspringen", command=lambda: beenden("ueberspringen")).pack(side="left", padx=4)
        ttk.Button(tasten, text="Ordner überspringen", command=lambda: beenden("ordner_ueberspringen")).pack(side="left", padx=4)
        ttk.Button(tasten, text="Kopie umbenennen", command=kopie).pack(side="left", padx=4)
        ersatztaste = ttk.Button(tasten, text="Archiv ersetzen ...", command=ersetzen)
        ersatztaste.pack(side="left", padx=4)
        if not im_archiv:
            ersatztaste.config(state="disabled")
        ttk.Button(rahmen, text="Sortierung abbrechen", command=abbrechen).pack(pady=(8, 0))
        dialog.protocol("WM_DELETE_WINDOW", lambda: beenden("ueberspringen"))
        dialog.grab_set()
        self.fenster.wait_window(dialog)
        return ergebnis[0]

    def astro_dialog(self, bild, vorschlag, katalog_namen, meldung, ziel):
        dialog = tk.Toplevel(self.fenster)
        dialog.title("Astro-Motiv prüfen")
        dialog.transient(self.fenster)
        dialog.resizable(False, False)
        rahmen = ttk.Frame(dialog, padding=16)
        rahmen.pack(fill="both", expand=True)
        ttk.Label(rahmen, text="Mögliches Astro-Motiv", font=("Segoe UI", 13, "bold")).pack()
        foto = self.vorschau_anzeigen(rahmen, bild, ziel, dialog)
        ttk.Label(rahmen, text=str(bild), wraplength=450, justify="center").pack()
        ttk.Label(rahmen, text=meldung, wraplength=500, justify="center").pack(pady=(8, 0))
        ttk.Label(rahmen, text="Vorschlag prüfen oder eigenes Motiv eingeben:").pack(pady=(12, 4))
        motiv = tk.StringVar(value=katalog_namen[0] if katalog_namen else vorschlag)
        namen = list(dict.fromkeys([*katalog_namen, *ASTRO_MOTIVE, "Unbekannt"]))
        auswahl = ttk.Combobox(rahmen, textvariable=motiv, values=namen, width=55)
        auswahl.pack()
        ergebnis = ["Unbekannt"]

        def uebernehmen():
            name = motiv.get().strip()
            if not ordnername_gueltig(name):
                messagebox.showwarning("Ungültiges Motiv", "Bitte einen gültigen Ordnernamen eingeben.", parent=dialog)
                return
            ergebnis[0] = name
            dialog.destroy()

        def kein_astro():
            ergebnis[0] = None
            dialog.destroy()

        def abbrechen():
            self.abbrechen()
            dialog.destroy()

        tasten = ttk.Frame(rahmen)
        tasten.pack(pady=(12, 0))
        ttk.Button(tasten, text="Kein Astro", command=kein_astro).pack(side="left", padx=4)
        ttk.Button(tasten, text="Übernehmen", command=uebernehmen).pack(side="left", padx=4)
        ttk.Button(rahmen, text="Sortierung abbrechen", command=abbrechen).pack(pady=(0, 4))
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()
        self.fenster.wait_window(dialog)
        return ergebnis[0]

    def nachrichten_verarbeiten(self):
        try:
            while True:
                art, daten = self.nachrichten.get_nowait()
                if art == "fortschritt":
                    if not self.abbruch_event.is_set():
                        text, wert, maximum = daten
                        self.status.set(text)
                        self.zaehler.set(f"{wert} / {maximum}")
                        self.balken.configure(maximum=maximum, value=wert)
                elif art == "duplikat":
                    quellbild, vorhanden, im_archiv, ziel, antwort = daten
                    try:
                        if self.abbruch_event.is_set():
                            antwort.put(("abbruch", ""))
                        else:
                            antwort.put(self.duplikat_dialog(quellbild, vorhanden, im_archiv, ziel))
                    except Exception as fehler:
                        antwort.put(("fehler", f"Duplikatdialog fehlgeschlagen: {fehler}"))
                elif art == "astro":
                    bild, vorschlag, katalog_namen, meldung, ziel, antwort = daten
                    try:
                        if self.abbruch_event.is_set():
                            antwort.put(("abbruch", ""))
                        else:
                            antwort.put(("ok", self.astro_dialog(bild, vorschlag, katalog_namen, meldung, ziel)))
                    except Exception as fehler:
                        antwort.put(("fehler", f"Astro-Dialog fehlgeschlagen: {fehler}"))
                elif art == "update_fortschritt":
                    if not self.abbruch_event.is_set():
                        wert, maximum = daten
                        self.status.set("Update wird heruntergeladen ...")
                        self.zaehler.set(f"{wert // 1048576} / {maximum // 1048576} MB")
                        self.balken.configure(maximum=maximum, value=wert)
                elif art in {"update_ergebnis", "update_fehler", "update_abgebrochen", "update_geladen"}:
                    if self.abbruch_event.is_set() and art in {"update_ergebnis", "update_geladen"}:
                        if art == "update_geladen":
                            try:
                                daten.unlink()
                            except OSError as fehler:
                                art, daten = "update_fehler", f"Das abgebrochene Setup konnte nicht gelöscht werden: {fehler}"
                            else:
                                art, daten = "update_abgebrochen", None
                        else:
                            art, daten = "update_abgebrochen", None
                    self.update_beenden()
                    if art == "update_fehler":
                        self.status.set("Update-Prüfung fehlgeschlagen.")
                        messagebox.showerror("Update", daten, parent=self.fenster)
                    elif art == "update_abgebrochen":
                        self.status.set("Update abgebrochen.")
                    elif art == "update_ergebnis" and daten is None:
                        self.status.set("Der FotoSortierer ist auf dem neuesten Stand.")
                        messagebox.showinfo("Update", "Der FotoSortierer ist auf dem neuesten Stand.", parent=self.fenster)
                    elif art == "update_ergebnis":
                        self.status.set(f"Version {daten.version} ist verfügbar.")
                        if messagebox.askyesno(
                            "Update verfügbar",
                            f"Version {daten.version} herunterladen?\n\n"
                            "Das Setup ist nicht digital signiert. Installiere es nur, wenn du dem Release vertraust.",
                            parent=self.fenster,
                        ):
                            self.update_laeuft = True
                            self.starttaste.config(state="disabled")
                            self.update_taste.config(state="disabled")
                            self.abbruchtaste.config(state="normal")
                            self.status.set("Update wird heruntergeladen ...")
                            threading.Thread(target=self.update_laden, args=(daten,), daemon=True).start()
                    else:
                        self.status.set(f"Setup heruntergeladen: {daten}")
                        if messagebox.askyesno(
                            "Update installieren",
                            "Das Setup jetzt starten? Der FotoSortierer wird dafür geschlossen.",
                            parent=self.fenster,
                        ):
                            try:
                                os.startfile(str(daten))
                            except OSError as fehler:
                                messagebox.showerror("Update", f"Setup konnte nicht gestartet werden:\n{fehler}", parent=self.fenster)
                            else:
                                self.fenster.destroy()
                                return
                else:
                    self.laeuft = False
                    self.starttaste.config(state="normal")
                    self.abbruchtaste.config(state="disabled")
                    self.duplikat_option.config(state="normal")
                    self.update_taste.config(state="normal")
                    for _, taste in self.ordnerfelder:
                        taste.config(state="normal")
                    if art == "fehler":
                        self.status.set("Sortierung abgebrochen. Bereits kopierte Bilder bleiben im Zielordner.")
                        messagebox.showerror("Fehler", daten, parent=self.fenster)
                    elif art == "abgebrochen":
                        self.status.set("Sortierung abgebrochen. Bereits kopierte Dateien bleiben im Zielordner.")
                    else:
                        self.ergebnis_anzeigen(daten)
        except Empty:
            pass
        self.fenster.after(100, self.nachrichten_verarbeiten)

    def ergebnis_anzeigen(self, ergebnis: SortierErgebnis):
        hinweis = f"{ergebnis.kopiert} Bilder und {ergebnis.raw_kopiert} RAW-Dateien in {ergebnis.ordner} Ordner sortiert."
        hinweis += f"\n{ergebnis.duplikate} identische Bilder und {ergebnis.raw_duplikate} RAW-Duplikate übersprungen."
        if ergebnis.ersetzt or ergebnis.raw_ersetzt:
            hinweis += f"\n{ergebnis.ersetzt} Bilder und {ergebnis.raw_ersetzt} RAW-Dateien im Archiv ersetzt."
        if ergebnis.fehler:
            hinweis += f"\n{len(ergebnis.fehler)} Hinweise:"
        self.ergebnis_text.set(hinweis)
        self.fehler_text.configure(state="normal")
        self.fehler_text.delete("1.0", "end")
        self.fehler_text.insert("1.0", "\n".join(ergebnis.fehler))
        self.fehler_text.configure(state="disabled")
        if ergebnis.fehler:
            self.fehler_text.pack(fill="both", expand=True, before=self.ergebnis_tasten)
        else:
            self.fehler_text.pack_forget()
        self.rahmen.pack_forget()
        self.ergebnis_rahmen.pack(fill="both", expand=True)

    def neuer_durchlauf(self):
        self.quelle.set("")
        self.status.set("Bitte einen neuen Quellordner auswählen.")
        self.zaehler.set("")
        self.balken.configure(value=0)
        self.ergebnis_rahmen.pack_forget()
        self.rahmen.pack(fill="both", expand=True)

    def schliessen(self):
        if self.laeuft or self.update_laeuft:
            messagebox.showwarning("Vorgang läuft", "Bitte den Vorgang zuerst beenden oder abbrechen.", parent=self.fenster)
        else:
            self.fenster.destroy()


def main():
    try:
        with einzelinstanz_sperre() as frei:
            if not frei:
                messagebox.showinfo("FotoSortierer", "Der FotoSortierer läuft bereits.")
                return
            fenster = tk.Tk()
            FotoSortierer(fenster)
            fenster.mainloop()
    except OSError as fehler:
        messagebox.showerror("FotoSortierer", f"Das Programm konnte nicht gestartet werden:\n{fehler}")


if __name__ == "__main__":
    main()