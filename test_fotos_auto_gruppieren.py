from contextlib import nullcontext
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from queue import Queue
from unittest.mock import MagicMock, patch

import torch
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

import fotos_auto_gruppieren as app
import astro_katalog


class Eingaben(dict):
    def to(self, device):
        return self


class TestProcessor:
    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            return Eingaben(bild=images.getpixel((0, 0)))
        return Eingaben(text=text)


class TestModel:
    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_image_features(self, bild):
        return torch.tensor([[1.0, 0.0] if bild[0] > 128 else [0.0, 1.0]])

    def get_text_features(self, text):
        return torch.tensor([[1.0, 0.0]] * len(text))


class AstroTestModel(TestModel):
    def get_text_features(self, text):
        return torch.tensor([
            [0.0, 1.0] if beschreibung == app.ASTRO_MOTIVE["Mond"] else [1.0, 0.0]
            for beschreibung in text
        ])


class EinzelinstanzTest(unittest.TestCase):
    def test_sperre_gilt_prozessuebergreifend_und_wird_freigegeben(self):
        name = f"Global\\FotoSortierer_Test_{uuid.uuid4()}"
        code = (
            "import sys\n"
            "import fotos_auto_gruppieren as app\n"
            "with app.einzelinstanz_sperre(sys.argv[1]) as frei:\n"
            "    print('frei' if frei else 'belegt')\n"
        )

        def anderer_prozess():
            return subprocess.run(
                [sys.executable, "-c", code, name], capture_output=True, text=True,
                check=True, timeout=60,
            ).stdout.strip()

        with app.einzelinstanz_sperre(name) as frei:
            self.assertTrue(frei)
            self.assertEqual(anderer_prozess(), "belegt")
        self.assertEqual(anderer_prozess(), "frei")

    def test_sperre_wird_auch_bei_fehlern_freigegeben(self):
        name = f"Global\\FotoSortierer_Test_{uuid.uuid4()}"
        with self.assertRaises(RuntimeError):
            with app.einzelinstanz_sperre(name):
                raise RuntimeError("Testfehler")
        with app.einzelinstanz_sperre(name) as frei:
            self.assertTrue(frei)

    def test_zweiter_start_zeigt_hinweis_ohne_hauptfenster(self):
        with patch.object(app, "einzelinstanz_sperre", return_value=nullcontext(False)), \
             patch.object(app.messagebox, "showinfo") as hinweis, \
             patch.object(app.tk, "Tk") as fenster:
            app.main()
        hinweis.assert_called_once_with("FotoSortierer", "Der FotoSortierer läuft bereits.")
        fenster.assert_not_called()


class SortierungTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.wurzel = Path(self.tmp.name)
        self.quelle = self.wurzel / "quelle"
        self.ziel = self.quelle / "ziel"
        self.ziel.mkdir(parents=True)
        self.model_patch = patch.object(app, "CLIPModel", TestModel)
        self.processor_patch = patch.object(app, "CLIPProcessor", TestProcessor)
        self.model_patch.start()
        self.processor_patch.start()
        self.addCleanup(self.model_patch.stop)
        self.addCleanup(self.processor_patch.stop)

    def bild(self, datei, farbe):
        Image.new("RGB", (4, 4), farbe).save(datei)

    def sortieren(self, quelle=None, ziel=None, entscheidung=None, astro_entscheidung=None):
        return app.sortiere_bilder(
            quelle or self.quelle, ziel or self.ziel, lambda *args: None, entscheidung, astro_entscheidung
        )

    def test_gruppen_einzelbilder_fehler_und_ziel_ausschliessen(self):
        self.bild(self.quelle / "eins.png", (255, 0, 0))
        self.bild(self.quelle / "zwei.png", (254, 0, 0))
        self.bild(self.quelle / "einzel.png", (0, 0, 255))
        (self.quelle / "defekt.png").write_bytes(b"kein bild")
        self.bild(self.ziel / "alt.png", (253, 0, 0))

        ergebnis = self.sortieren()

        self.assertEqual(ergebnis.kopiert, 3)
        self.assertEqual(ergebnis.ordner, 2)
        self.assertEqual(ergebnis.duplikate, 0)
        self.assertEqual(len(ergebnis.fehler), 1)
        self.assertIn("defekt.png", ergebnis.fehler[0])
        self.assertTrue((self.ziel / "Aquarium" / "eins.png").is_file())
        self.assertTrue((self.ziel / "Aquarium" / "zwei.png").is_file())
        self.assertTrue((self.ziel / "Ohne" / "einzel.png").is_file())
        self.assertFalse((self.ziel / "Aquarium" / "alt.png").exists())
        self.assertTrue((self.quelle / "eins.png").is_file())

    def test_doppelte_dateinamen_werden_nicht_ueberschrieben(self):
        self.bild(self.quelle / "einzel.png", (0, 0, 255))
        vorhandener_ordner = self.ziel / "Ohne"
        vorhandener_ordner.mkdir()
        (vorhandener_ordner / "einzel.png").write_bytes(b"vorhanden")

        self.sortieren()

        self.assertEqual((vorhandener_ordner / "einzel.png").read_bytes(), b"vorhanden")
        self.assertTrue((vorhandener_ordner / "einzel_1.png").is_file())

    def test_ungueltige_ordnerbeziehung_wird_abgelehnt(self):
        with self.assertRaises(ValueError):
            self.sortieren(self.quelle, self.quelle)
        with self.assertRaises(ValueError):
            self.sortieren(self.ziel, self.quelle)

    def test_nur_defekte_bilder_zeigen_fehler(self):
        (self.quelle / "defekt.png").write_bytes(b"kein bild")
        with self.assertRaisesRegex(ValueError, "defekt.png"):
            self.sortieren()

    def test_einzelbild_wird_bestehendem_archivordner_zugeordnet(self):
        archivtitel = self.ziel / "Mein Aquarium"
        archivtitel.mkdir()
        self.bild(archivtitel / "alt.png", (255, 0, 0))
        self.bild(self.quelle / "neu.png", (254, 0, 0))

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.kopiert, ergebnis.ordner), (1, 1))
        self.assertTrue((archivtitel / "neu.png").exists())
        self.assertFalse((self.ziel / "Ohne").exists())

    def test_duplikate_im_archiv_und_in_quelle_werden_uebersprungen(self):
        archiv = self.ziel / "Ohne"
        archiv.mkdir()
        self.bild(archiv / "archiv.png", (255, 0, 0))
        self.bild(self.quelle / "schon_da.png", (255, 0, 0))
        self.bild(self.quelle / "neu.png", (0, 0, 255))
        self.bild(self.quelle / "neu_kopie.png", (0, 0, 255))

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.kopiert, ergebnis.ordner, ergebnis.duplikate), (1, 1, 2))
        self.assertTrue((archiv / "neu.png").is_file())
        self.assertFalse((archiv / "schon_da.png").exists())
        self.assertFalse((archiv / "neu_kopie.png").exists())

    def test_nur_duplikate_liefern_uebersicht(self):
        self.bild(self.ziel / "archiv.png", (255, 0, 0))
        self.bild(self.quelle / "duplikat.png", (255, 0, 0))
        ergebnis = self.sortieren()
        self.assertEqual((ergebnis.kopiert, ergebnis.ordner, ergebnis.duplikate), (0, 0, 1))

    def test_ordner_ueberspringen_betrifft_nur_duplikate_dieses_ordners(self):
        archiv = self.ziel / "Archiv"
        archiv.mkdir()
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        raw_archiv = self.ziel / "raw" / "Archiv"
        raw_archiv.mkdir(parents=True)
        (raw_archiv / "alt.nef").write_bytes(b"identische rohdatei")
        album = self.quelle / "album"
        unterordner = album / "unterordner"
        anderer_ordner = self.quelle / "anderer_ordner"
        unterordner.mkdir(parents=True)
        anderer_ordner.mkdir()
        inhalt = (archiv / "alt.jpg").read_bytes()
        for nummer in range(200):
            (album / f"bild{nummer:03}.jpg").write_bytes(inhalt)
        (album / "bild000.nef").write_bytes(b"identische rohdatei")
        self.bild(album / "neu.jpg", (0, 0, 255))
        (album / "neu.nef").write_bytes(b"neue rohdatei")
        (unterordner / "bild.jpg").write_bytes(inhalt)
        (anderer_ordner / "bild.jpg").write_bytes(inhalt)

        def entscheiden(quelle, duplikat, im_archiv):
            return ("ordner_ueberspringen" if quelle.parent == album else "ueberspringen", "")

        entscheidung = MagicMock(side_effect=entscheiden)
        ergebnis = self.sortieren(entscheidung=entscheidung)

        self.assertEqual((ergebnis.duplikate, ergebnis.raw_duplikate), (202, 1))
        self.assertEqual((ergebnis.kopiert, ergebnis.raw_kopiert), (1, 1))
        self.assertEqual(entscheidung.call_count, 3)
        self.assertEqual({aufruf.args[0].parent for aufruf in entscheidung.call_args_list},
                         {album, unterordner, anderer_ordner})
        self.assertTrue((self.ziel / "Ohne" / "neu.jpg").is_file())
        self.assertEqual((self.ziel / "raw" / "Ohne" / "neu.nef").read_bytes(), b"neue rohdatei")
        self.assertTrue((album / "bild000.jpg").is_file())
        self.assertTrue((archiv / "alt.jpg").is_file())

    def test_ordner_ueberspringen_gilt_nicht_im_naechsten_durchlauf(self):
        self.bild(self.ziel / "archiv.jpg", (255, 0, 0))
        (self.quelle / "duplikat.jpg").write_bytes((self.ziel / "archiv.jpg").read_bytes())
        entscheidung = MagicMock(return_value=("ordner_ueberspringen", ""))
        self.sortieren(entscheidung=entscheidung)
        self.sortieren(entscheidung=entscheidung)
        self.assertEqual(entscheidung.call_count, 2)

    def test_abbruch_nach_kopie_erhaelt_dateien_und_stoppt_den_lauf(self):
        (self.quelle / "eins.nef").write_bytes(b"eins")
        (self.quelle / "zwei.nef").write_bytes(b"zwei")
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.nachrichten = Queue()
        kopieren = app.shutil.copy2

        def kopieren_und_abbrechen(quelle, ziel):
            ergebnis = kopieren(quelle, ziel)
            oberflaeche.abbruch_event.set()
            return ergebnis

        with patch.object(app.shutil, "copy2", side_effect=kopieren_und_abbrechen):
            oberflaeche.ausfuehren(self.quelle, self.ziel)

        nachrichten = []
        while not oberflaeche.nachrichten.empty():
            nachrichten.append(oberflaeche.nachrichten.get_nowait())
        self.assertEqual(nachrichten[-1], ("abgebrochen", None))
        self.assertEqual((self.ziel / "raw" / "Ohne" / "eins.nef").read_bytes(), b"eins")
        self.assertFalse((self.ziel / "raw" / "Ohne" / "zwei.nef").exists())
        self.assertEqual((self.quelle / "eins.nef").read_bytes(), b"eins")
        self.assertEqual((self.quelle / "zwei.nef").read_bytes(), b"zwei")

    def test_alle_duplikate_ueberspringen_verarbeitet_neue_bilder_und_raw(self):
        archiv = self.ziel / "Archiv"
        archiv.mkdir()
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        raw_archiv = self.ziel / "raw" / "Archiv"
        raw_archiv.mkdir(parents=True)
        (raw_archiv / "alt.nef").write_bytes(b"identische rohdatei")
        for ordnername in ("album", "anderes_album"):
            ordner = self.quelle / ordnername
            ordner.mkdir()
            (ordner / "alt.jpg").write_bytes((archiv / "alt.jpg").read_bytes())
        (self.quelle / "album" / "alt.nef").write_bytes(b"identische rohdatei")
        self.bild(self.quelle / "album" / "neu.jpg", (0, 0, 255))
        (self.quelle / "album" / "neu.nef").write_bytes(b"neue rohdatei")
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.nachrichten = Queue()

        with patch.object(app, "Queue", side_effect=AssertionError("Es darf kein Dialog geöffnet werden")):
            oberflaeche.ausfuehren(self.quelle, self.ziel, True)

        nachrichten = []
        while not oberflaeche.nachrichten.empty():
            nachrichten.append(oberflaeche.nachrichten.get_nowait())
        art, ergebnis = nachrichten[-1]
        self.assertEqual(art, "fertig", ergebnis)
        self.assertEqual((ergebnis.duplikate, ergebnis.raw_duplikate), (2, 1))
        self.assertEqual((ergebnis.kopiert, ergebnis.raw_kopiert), (1, 1))
        self.assertTrue((self.ziel / "Ohne" / "neu.jpg").is_file())
        self.assertEqual((self.ziel / "raw" / "Ohne" / "neu.nef").read_bytes(), b"neue rohdatei")
        self.assertTrue((self.quelle / "album" / "alt.jpg").is_file())

    def test_unpassender_gleichnamiger_archivordner_wird_nicht_vermischt(self):
        vorhandener_ordner = self.ziel / "Aquarium"
        vorhandener_ordner.mkdir()
        self.bild(vorhandener_ordner / "alt.png", (0, 0, 255))
        self.bild(self.quelle / "eins.png", (255, 0, 0))
        self.bild(self.quelle / "zwei.png", (254, 0, 0))

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.kopiert, ergebnis.ordner), (2, 1))
        self.assertTrue((self.ziel / "Aquarium_2" / "eins.png").is_file())
        self.assertFalse((vorhandener_ordner / "eins.png").exists())

    def test_beschaedigte_archivbilder_werden_gemeldet(self):
        archiv = self.ziel / "Archiv"
        archiv.mkdir()
        (archiv / "defekt.png").write_bytes(b"kein bild")
        self.bild(self.quelle / "neu.png", (255, 0, 0))

        ergebnis = self.sortieren()

        self.assertEqual(ergebnis.kopiert, 1)
        self.assertEqual(len(ergebnis.fehler), 1)
        self.assertIn("Archivbild", ergebnis.fehler[0])

    def test_jpg_und_raw_landen_in_gespiegelten_themenordnern(self):
        self.bild(self.quelle / "eins.jpg", (255, 0, 0))
        self.bild(self.quelle / "zwei.JPG", (230, 20, 0))
        (self.quelle / "EINS.NEF").write_bytes(b"raw eins")
        (self.quelle / "zwei.cr2").write_bytes(b"raw zwei")

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.kopiert, ergebnis.raw_kopiert, ergebnis.ordner), (2, 2, 2))
        self.assertTrue((self.ziel / "Aquarium" / "eins.jpg").exists())
        self.assertEqual((self.ziel / "raw" / "Aquarium" / "eins.NEF").read_bytes(), b"raw eins")
        self.assertEqual((self.ziel / "raw" / "Aquarium" / "zwei.cr2").read_bytes(), b"raw zwei")
        self.assertTrue((self.quelle / "EINS.NEF").exists())

    def test_nur_raw_ohne_jpg_und_alle_formate(self):
        for index, endung in enumerate(sorted(app.RAW_DATEIENDUNGEN - app.FITS_ENDUNGEN)):
            (self.quelle / f"bild{index}{endung.upper()}").write_bytes(endung.encode())

        with patch.object(TestModel, "from_pretrained", side_effect=AssertionError("Modell darf nicht geladen werden")):
            ergebnis = self.sortieren()

        self.assertEqual(ergebnis.kopiert, 0)
        self.assertEqual(ergebnis.raw_kopiert, 11)
        self.assertEqual(ergebnis.ordner, 1)
        self.assertEqual(len(list((self.ziel / "raw" / "Ohne").iterdir())), 11)

    def test_fits_mit_jpg_spiegelt_dessen_ordner(self):
        self.bild(self.quelle / "aufnahme.jpg", (255, 0, 0))
        (self.quelle / "aufnahme.FITS").write_bytes(b"passende fits")
        with patch.object(app, "katalog_vorschlaege") as katalog:
            ergebnis = self.sortieren()
        self.assertEqual(ergebnis.raw_kopiert, 1)
        self.assertEqual((self.ziel / "raw" / "Ohne" / "aufnahme.FITS").read_bytes(), b"passende fits")
        katalog.assert_not_called()

    def test_fits_ohne_jpg_fragt_katalogtreffer_ab(self):
        datei = self.quelle / "orion.fit"
        fits.writeto(datei, np.arange(100, dtype=np.float32).reshape(10, 10))
        entscheidung = MagicMock(return_value="M42 - Orionnebel (NGC 1976)")
        with patch.object(app, "katalog_vorschlaege", return_value=astro_katalog.KatalogErgebnis(
            ["M42 - Orionnebel (NGC 1976)"], "Ein Treffer"
        )):
            ergebnis = self.sortieren(astro_entscheidung=entscheidung)
        self.assertEqual(ergebnis.raw_kopiert, 1)
        self.assertEqual((self.ziel / "raw" / "Astro" / "M42 - Orionnebel (NGC 1976)" / "orion.fit").read_bytes(), datei.read_bytes())
        entscheidung.assert_called_once_with(datei, "Unbekannt", ["M42 - Orionnebel (NGC 1976)"], "Ein Treffer")

    def test_fits_fehler_wird_gemeldet_und_nachgefragt(self):
        datei = self.quelle / "defekt.fits"
        datei.write_bytes(b"kein FITS")
        entscheidung = MagicMock(return_value="Unbekannt")
        ergebnis = self.sortieren(astro_entscheidung=entscheidung)
        self.assertTrue((self.ziel / "raw" / "Astro" / "Unbekannt" / datei.name).exists())
        self.assertTrue(any("OpenNGC-Bestimmung fehlgeschlagen" in f for f in ergebnis.fehler))
        self.assertIn("fehlgeschlagen", entscheidung.call_args.args[3])

    def test_fits_mit_wcs_und_echtem_katalog_wird_einsortiert(self):
        datei = self.quelle / "orion.fits"
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [83.822, -5.391]
        wcs.wcs.crpix = [50.5, 50.5]
        wcs.wcs.cdelt = [-0.01, 0.01]
        fits.writeto(datei, np.arange(10000, dtype=np.float32).reshape(100, 100), wcs.to_header())
        entscheidung = MagicMock(side_effect=lambda pfad, vorschlag, namen, meldung:
                                  next(name for name in namen if name.startswith("M42 -")))
        ergebnis = self.sortieren(astro_entscheidung=entscheidung)
        self.assertEqual(ergebnis.fehler, [])
        self.assertEqual(ergebnis.raw_kopiert, 1)
        self.assertEqual(
            (self.ziel / "raw" / "Astro" / "M42 - Orionnebel (NGC 1976)" / datei.name).read_bytes(),
            datei.read_bytes(),
        )

    def test_raw_zu_bereits_im_archiv_vorhandenem_jpg(self):
        archiv = self.ziel / "Aquarium"
        archiv.mkdir()
        self.bild(archiv / "archiv.jpg", (255, 0, 0))
        (self.quelle / "original.jpg").write_bytes((archiv / "archiv.jpg").read_bytes())
        (self.quelle / "original.nef").write_bytes(b"rohdatei")

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.kopiert, ergebnis.duplikate, ergebnis.raw_kopiert), (0, 1, 1))
        self.assertEqual((self.ziel / "raw" / "Aquarium" / "archiv.nef").read_bytes(), b"rohdatei")

    def test_bereits_vorhandene_raw_datei_wird_nicht_erneut_kopiert(self):
        archiv = self.ziel / "raw" / "Aquarium"
        archiv.mkdir(parents=True)
        (archiv / "alt.nef").write_bytes(b"gleiche rohdatei")
        (self.quelle / "neu.NEF").write_bytes(b"gleiche rohdatei")

        ergebnis = self.sortieren()

        self.assertEqual((ergebnis.raw_kopiert, ergebnis.raw_duplikate, ergebnis.ordner), (0, 1, 0))
        self.assertEqual(list(archiv.iterdir()), [archiv / "alt.nef"])

    def test_namenskonflikt_bei_raw_benennt_beide_dateien_gleich_um(self):
        archiv = self.ziel / "raw" / "Ohne"
        archiv.mkdir(parents=True)
        (archiv / "foto.NEF").write_bytes(b"vorhanden")
        self.bild(self.quelle / "foto.jpg", (255, 0, 0))
        (self.quelle / "foto.NEF").write_bytes(b"neu")

        ergebnis = self.sortieren()

        self.assertEqual(ergebnis.raw_kopiert, 1)
        self.assertTrue((self.ziel / "Ohne" / "foto_1.jpg").is_file())
        self.assertEqual((archiv / "foto_1.NEF").read_bytes(), b"neu")
        self.assertEqual((archiv / "foto.NEF").read_bytes(), b"vorhanden")

    def test_mehrdeutiges_jpg_legt_raw_mit_hinweis_in_ohne_ab(self):
        self.bild(self.quelle / "foto.jpg", (255, 0, 0))
        self.bild(self.quelle / "foto.jpeg", (0, 0, 255))
        (self.quelle / "foto.nef").write_bytes(b"rohdatei")

        ergebnis = self.sortieren()

        self.assertTrue((self.ziel / "raw" / "Ohne" / "foto.nef").is_file())
        self.assertTrue(any("nicht eindeutig" in fehler for fehler in ergebnis.fehler))

    def test_jpg_im_raw_ordner_wird_nicht_als_themenarchiv_genutzt(self):
        archiv = self.ziel / "raw" / "Aquarium"
        archiv.mkdir(parents=True)
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        self.bild(self.quelle / "neu.jpg", (230, 0, 0))
        (self.quelle / "neu.nef").write_bytes(b"rohdatei")

        ergebnis = self.sortieren()

        self.assertEqual(ergebnis.fehler, [])
        self.assertTrue((self.ziel / "Ohne" / "neu.jpg").is_file())
        self.assertTrue((self.ziel / "raw" / "Ohne" / "neu.nef").is_file())

    def test_umbenannte_kopie_im_archiv_mit_passender_raw_datei(self):
        archiv = self.ziel / "Aquarium"
        archiv.mkdir()
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        (self.quelle / "neu.jpg").write_bytes((archiv / "alt.jpg").read_bytes())
        (self.quelle / "neu.nef").write_bytes(b"neue rohdatei")
        entscheidung = MagicMock(return_value=("umbenennen", "wunsch.jpg"))

        ergebnis = self.sortieren(entscheidung=entscheidung)

        self.assertEqual((ergebnis.kopiert, ergebnis.duplikate, ergebnis.raw_kopiert), (1, 0, 1))
        self.assertTrue((archiv / "wunsch.jpg").exists())
        self.assertTrue((archiv / "alt.jpg").exists())
        self.assertEqual((self.ziel / "raw" / "Aquarium" / "wunsch.nef").read_bytes(), b"neue rohdatei")
        entscheidung.assert_called_once_with(self.quelle / "neu.jpg", archiv / "alt.jpg", True)

    def test_bestaetigtes_ersetzen_erhaelt_quelle_und_archivinhalt(self):
        archiv = self.ziel / "Aquarium"
        archiv.mkdir()
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        (self.quelle / "neu.jpg").write_bytes((archiv / "alt.jpg").read_bytes())
        originalinhalt = (archiv / "alt.jpg").read_bytes()

        with patch.object(app.os, "replace", wraps=app.os.replace) as ersetzen:
            ergebnis = self.sortieren(entscheidung=lambda *args: ("ersetzen", ""))

        self.assertEqual((ergebnis.kopiert, ergebnis.duplikate, ergebnis.ersetzt), (0, 0, 1))
        self.assertEqual((archiv / "alt.jpg").read_bytes(), originalinhalt)
        self.assertEqual((self.quelle / "neu.jpg").read_bytes(), originalinhalt)
        ersetzen.assert_called_once()
        self.assertEqual(list(archiv.iterdir()), [archiv / "alt.jpg"])

    def test_veraenderte_archivdatei_wird_nicht_ersetzt(self):
        archiv = self.ziel / "Aquarium"
        archiv.mkdir()
        self.bild(archiv / "alt.jpg", (255, 0, 0))
        (self.quelle / "neu.jpg").write_bytes((archiv / "alt.jpg").read_bytes())

        def entscheiden(*args):
            (archiv / "alt.jpg").write_bytes(b"inzwischen veraendert")
            return "ersetzen", ""

        with self.assertRaisesRegex(ValueError, "nicht ersetzt"):
            self.sortieren(entscheidung=entscheiden)
        self.assertEqual((archiv / "alt.jpg").read_bytes(), b"inzwischen veraendert")
        self.assertTrue((self.quelle / "neu.jpg").is_file())
        self.assertEqual(list(archiv.iterdir()), [archiv / "alt.jpg"])

    def test_quellduplikat_darf_nicht_ersetzt_werden(self):
        self.bild(self.quelle / "eins.jpg", (255, 0, 0))
        (self.quelle / "zwei.jpg").write_bytes((self.quelle / "eins.jpg").read_bytes())
        entscheidung = MagicMock(return_value=("ersetzen", ""))

        ergebnis = self.sortieren(entscheidung=entscheidung)

        self.assertTrue(any("Nur vorhandene Archivdateien" in fehler for fehler in ergebnis.fehler))
        self.assertTrue((self.quelle / "eins.jpg").is_file())
        self.assertTrue((self.quelle / "zwei.jpg").is_file())
        self.assertFalse(entscheidung.call_args.args[2])

    def test_raw_duplikat_kann_umbenannt_oder_ersetzt_werden(self):
        archiv = self.ziel / "raw" / "Ohne"
        archiv.mkdir(parents=True)
        (archiv / "alt.nef").write_bytes(b"identische rohdatei")
        (self.quelle / "neu.nef").write_bytes(b"identische rohdatei")

        ergebnis = self.sortieren(entscheidung=lambda *args: ("umbenennen", "kopie.nef"))

        self.assertEqual(ergebnis.raw_kopiert, 1)
        self.assertEqual((archiv / "kopie.nef").read_bytes(), b"identische rohdatei")
        with patch.object(app.os, "replace", wraps=app.os.replace) as ersetzen:
            ergebnis = self.sortieren(entscheidung=lambda *args: ("ersetzen", ""))
        self.assertEqual(ergebnis.raw_ersetzt, 1)
        ersetzen.assert_called_once()
        self.assertEqual((self.quelle / "neu.nef").read_bytes(), b"identische rohdatei")

    def test_kopiename_darf_nicht_aus_ordner_ausbrechen(self):
        for name in ("..\\fremd.jpg", "C:\\fremd.jpg", "NUL.jpg", "bild.png", "bild.jpg "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                app.dateiname_pruefen(name, Path("bild.jpg"))

    def test_astromotiv_mit_raw_und_normalem_einzelbild(self):
        self.bild(self.quelle / "mond.jpg", (0, 0, 255))
        (self.quelle / "mond.nef").write_bytes(b"mond raw")
        self.bild(self.quelle / "normal.jpg", (255, 0, 0))
        astro_entscheidung = MagicMock(return_value="Orionnebel")

        with patch.object(app, "CLIPModel", AstroTestModel):
            ergebnis = self.sortieren(astro_entscheidung=astro_entscheidung)

        self.assertEqual((ergebnis.kopiert, ergebnis.raw_kopiert), (2, 1))
        self.assertTrue((self.ziel / "Astro" / "Orionnebel" / "mond.jpg").exists())
        self.assertEqual((self.ziel / "raw" / "Astro" / "Orionnebel" / "mond.nef").read_bytes(), b"mond raw")
        self.assertTrue((self.ziel / "Ohne" / "normal.jpg").exists())
        astro_entscheidung.assert_called_once_with(
            self.quelle / "mond.jpg", "Mond", [],
            "Mond, Sonne und Planeten sind nicht im OpenNGC-Deep-Sky-Katalog enthalten.",
        )

    def test_astro_unbekannt_und_ablehnung(self):
        self.bild(self.quelle / "eins.jpg", (0, 0, 255))
        self.bild(self.quelle / "zwei.jpg", (0, 10, 255))
        astro_entscheidung = MagicMock(side_effect=["Unbekannt", None])

        with patch.object(app, "CLIPModel", AstroTestModel):
            self.sortieren(astro_entscheidung=astro_entscheidung)

        self.assertTrue((self.ziel / "Astro" / "Unbekannt" / "eins.jpg").exists())
        self.assertTrue((self.ziel / "Ohne" / "zwei.jpg").exists())

    def test_verschachtelte_archivordner_und_raw_bleiben_zugeordnet(self):
        archiv = self.ziel / "Astro" / "Mond"
        archiv.mkdir(parents=True)
        self.bild(archiv / "alt.jpg", (0, 0, 255))
        self.bild(self.quelle / "neu.jpg", (0, 20, 255))
        (self.quelle / "neu.nef").write_bytes(b"rohdatei")

        ergebnis = self.sortieren()

        self.assertEqual(ergebnis.kopiert, 1)
        self.assertTrue((archiv / "neu.jpg").exists())
        self.assertTrue((self.ziel / "raw" / "Astro" / "Mond" / "neu.nef").exists())

    def test_ungueltiger_astromotivname_wird_abgelehnt(self):
        self.bild(self.quelle / "mond.jpg", (0, 0, 255))
        with patch.object(app, "CLIPModel", AstroTestModel):
            with self.assertRaisesRegex(ValueError, "Ungültiger Astro-Ordnername"):
                self.sortieren(astro_entscheidung=lambda *_: "..\\ausbruch")
        self.assertEqual(list(self.ziel.iterdir()), [])

    def test_ausserhalb_des_archivs_liegender_zielordner_wird_abgelehnt(self):
        ordner = MagicMock()
        ordner.resolve.return_value = self.wurzel / "ausserhalb"
        with self.assertRaisesRegex(ValueError, "außerhalb des Archivs"):
            app.archivordner_pruefen(ordner, self.ziel)


class OberflaecheTest(unittest.TestCase):
    def test_update_fehler_wird_im_hauptthread_angezeigt(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.status = MagicMock()
        oberflaeche.starttaste = MagicMock()
        oberflaeche.abbruchtaste = MagicMock()
        oberflaeche.update_taste = MagicMock()
        oberflaeche.update_laeuft = True
        oberflaeche.nachrichten.put(("update_fehler", "Kein Release gefunden"))
        with patch.object(app.messagebox, "showerror") as hinweis:
            oberflaeche.nachrichten_verarbeiten()
        hinweis.assert_called_once_with("Update", "Kein Release gefunden", parent=oberflaeche.fenster)
        self.assertFalse(oberflaeche.update_laeuft)
        oberflaeche.starttaste.config.assert_called_once_with(state="normal")

    def test_update_suche_meldet_fehler_an_die_oberflaeche(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        with patch.object(app, "update_pruefen", side_effect=RuntimeError("Netzfehler")):
            oberflaeche.update_suchen()
        self.assertEqual(oberflaeche.nachrichten.get_nowait(), ("update_fehler", "Netzfehler"))

    def test_titel_zeigt_die_setup_version(self):
        setup = Path(app.__file__).parent / "FotoSortierer_Setup.iss"
        version = next(
            zeile.removeprefix("AppVersion=").strip()
            for zeile in setup.read_text(encoding="utf-8").splitlines()
            if zeile.startswith("AppVersion=")
        )
        fenster = MagicMock()
        with patch.multiple(app.tk, StringVar=MagicMock(), BooleanVar=MagicMock(), Canvas=MagicMock(), Text=MagicMock()), \
             patch.multiple(app.ttk, Frame=MagicMock(), Label=MagicMock(), Button=MagicMock(),
                            Checkbutton=MagicMock(), Progressbar=MagicMock()):
            app.FotoSortierer(fenster)
        fenster.title.assert_called_once_with(f"Foto-Themen-Sortierer - Version {version}")

    def test_start_uebernimmt_duplikatoption_und_setzt_abbruch_zurueck(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        for name in ("quelle", "ziel", "alle_duplikate_ueberspringen", "starttaste",
                     "abbruchtaste", "duplikat_option", "update_taste", "status", "zaehler", "balken"):
            setattr(oberflaeche, name, MagicMock())
        oberflaeche.quelle.get.return_value = "quelle"
        oberflaeche.ziel.get.return_value = "ziel"
        oberflaeche.alle_duplikate_ueberspringen.get.return_value = True
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.abbruch_event.set()
        oberflaeche.ordnerfelder = []
        with patch.object(app.threading, "Thread") as thread:
            oberflaeche.starten()
        self.assertFalse(oberflaeche.abbruch_event.is_set())
        self.assertEqual(thread.call_args.kwargs["args"], (Path("quelle"), Path("ziel"), True))
        oberflaeche.duplikat_option.config.assert_called_once_with(state="disabled")
        thread.return_value.start.assert_called_once_with()

    def test_abbruchmeldung_gibt_oberflaeche_wieder_frei(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.abbruch_event.set()
        oberflaeche.starttaste = MagicMock()
        oberflaeche.abbruchtaste = MagicMock()
        oberflaeche.duplikat_option = MagicMock()
        oberflaeche.update_taste = MagicMock()
        oberflaeche.status = MagicMock()
        oberflaeche.ordnerfelder = [(MagicMock(), MagicMock())]
        oberflaeche.laeuft = True
        oberflaeche.nachrichten.put(("abgebrochen", None))

        oberflaeche.nachrichten_verarbeiten()

        self.assertFalse(oberflaeche.laeuft)
        oberflaeche.starttaste.config.assert_called_once_with(state="normal")
        oberflaeche.abbruchtaste.config.assert_called_once_with(state="disabled")
        oberflaeche.duplikat_option.config.assert_called_once_with(state="normal")
        oberflaeche.status.set.assert_called_once_with(
            "Sortierung abgebrochen. Bereits kopierte Dateien bleiben im Zielordner."
        )

    def test_abbrechen_setzt_signal_und_verhindert_ausstehende_dialoge(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.abbruchtaste = MagicMock()
        oberflaeche.status = MagicMock()
        oberflaeche.duplikat_dialog = MagicMock()
        oberflaeche.laeuft = True
        antwort = Queue()
        oberflaeche.nachrichten.put(("duplikat", (Path("bild.jpg"), Path("alt.jpg"), True, Path("ziel"), antwort)))

        oberflaeche.abbrechen()
        oberflaeche.nachrichten_verarbeiten()

        self.assertTrue(oberflaeche.abbruch_event.is_set())
        self.assertEqual(antwort.get_nowait(), ("abbruch", ""))
        oberflaeche.duplikat_dialog.assert_not_called()
        oberflaeche.abbruchtaste.config.assert_called_once_with(state="disabled")

    def test_duplikatdialog_bietet_ordner_ueberspringen(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.vorschau_anzeigen = MagicMock()
        tasten = {}

        def taste(*args, **kwargs):
            tasten[kwargs["text"]] = kwargs["command"]
            return MagicMock()

        oberflaeche.fenster.wait_window.side_effect = lambda dialog: tasten["Ordner überspringen"]()
        with patch.object(app.tk, "Toplevel"), patch.object(app.tk, "StringVar"), \
             patch.object(app.ttk, "Frame"), patch.object(app.ttk, "Label"), \
             patch.object(app.ttk, "Entry"), patch.object(app.ttk, "Button", side_effect=taste):
            antwort = oberflaeche.duplikat_dialog(Path("bild.jpg"), Path("archiv.jpg"), True, Path("ziel"))
        self.assertEqual(antwort, ("ordner_ueberspringen", ""))

    def test_modal_dialoge_bieten_sortierung_abbrechen(self):
        for art in ("duplikat", "astro"):
            with self.subTest(art=art):
                oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
                oberflaeche.fenster = MagicMock()
                oberflaeche.vorschau_anzeigen = MagicMock()
                oberflaeche.abbrechen = MagicMock()
                tasten = {}

                def taste(*args, **kwargs):
                    tasten[kwargs["text"]] = kwargs["command"]
                    return MagicMock()

                oberflaeche.fenster.wait_window.side_effect = lambda dialog: tasten["Sortierung abbrechen"]()
                with patch.object(app.tk, "Toplevel"), patch.object(app.tk, "StringVar"), \
                     patch.object(app.ttk, "Frame"), patch.object(app.ttk, "Label"), \
                     patch.object(app.ttk, "Entry"), patch.object(app.ttk, "Combobox"), \
                     patch.object(app.ttk, "Button", side_effect=taste):
                    if art == "duplikat":
                        ergebnis = oberflaeche.duplikat_dialog(Path("bild.jpg"), Path("alt.jpg"), True, Path("ziel"))
                        self.assertEqual(ergebnis, ("abbruch", ""))
                    else:
                        oberflaeche.astro_dialog(Path("bild.jpg"), "Mond", [], "", Path("ziel"))
                oberflaeche.abbrechen.assert_called_once_with()

    def test_ergebnis_und_neuer_durchlauf(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        for name in (
            "ergebnis_text", "fehler_text", "ergebnis_tasten", "rahmen",
            "ergebnis_rahmen", "quelle", "ziel", "status", "zaehler", "balken",
        ):
            setattr(oberflaeche, name, MagicMock())

        oberflaeche.ergebnis_anzeigen(app.SortierErgebnis(500, 37, 2, ["Fehler bei Bild"]))

        oberflaeche.ergebnis_text.set.assert_called_once_with(
            "500 Bilder und 0 RAW-Dateien in 37 Ordner sortiert.\n"
            "2 identische Bilder und 0 RAW-Duplikate übersprungen.\n"
            "1 Hinweise:"
        )
        oberflaeche.fehler_text.insert.assert_called_once_with("1.0", "Fehler bei Bild")
        oberflaeche.rahmen.pack_forget.assert_called_once()
        oberflaeche.ergebnis_rahmen.pack.assert_called_once()

        oberflaeche.neuer_durchlauf()

        oberflaeche.quelle.set.assert_called_once_with("")
        oberflaeche.ziel.set.assert_not_called()
        oberflaeche.ergebnis_rahmen.pack_forget.assert_called_once()
        oberflaeche.rahmen.pack.assert_called_once()

    def test_duplikat_und_astro_anfragen_werden_an_dialoge_weitergeleitet(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.duplikat_dialog = MagicMock(return_value=("umbenennen", "neu.jpg"))
        oberflaeche.astro_dialog = MagicMock(return_value="Unbekannt")
        bild, archiv, ziel = Path("bild.jpg"), Path("archiv.jpg"), Path("ziel")
        duplikat_antwort, astro_antwort = Queue(), Queue()
        oberflaeche.nachrichten.put(("duplikat", (bild, archiv, True, ziel, duplikat_antwort)))
        oberflaeche.nachrichten.put(("astro", (bild, "Mond", ["M42"], "Hinweis", ziel, astro_antwort)))

        oberflaeche.nachrichten_verarbeiten()

        self.assertEqual(duplikat_antwort.get_nowait(), ("umbenennen", "neu.jpg"))
        self.assertEqual(astro_antwort.get_nowait(), ("ok", "Unbekannt"))
        oberflaeche.duplikat_dialog.assert_called_once_with(bild, archiv, True, ziel)
        oberflaeche.astro_dialog.assert_called_once_with(bild, "Mond", ["M42"], "Hinweis", ziel)
        oberflaeche.fenster.after.assert_called_once()

    def test_dialogfehler_werden_an_worker_gemeldet(self):
        oberflaeche = app.FotoSortierer.__new__(app.FotoSortierer)
        oberflaeche.fenster = MagicMock()
        oberflaeche.nachrichten = Queue()
        oberflaeche.abbruch_event = threading.Event()
        oberflaeche.astro_dialog = MagicMock(side_effect=RuntimeError("Dialogfehler"))
        antwort = Queue()
        oberflaeche.nachrichten.put(("astro", (Path("bild.jpg"), "Mond", [], "Hinweis", Path("ziel"), antwort)))

        oberflaeche.nachrichten_verarbeiten()

        self.assertEqual(antwort.get_nowait(), ("fehler", "Astro-Dialog fehlgeschlagen: Dialogfehler"))


class AstroKatalogTest(unittest.TestCase):
    def test_echter_katalog_und_fits_koordinaten(self):
        with tempfile.TemporaryDirectory() as tmp:
            datei = Path(tmp) / "orion.fits"
            wcs = WCS(naxis=2)
            wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            wcs.wcs.crval = [83.822, -5.391]
            wcs.wcs.crpix = [50.5, 50.5]
            wcs.wcs.cdelt = [-0.01, 0.01]
            fits.writeto(datei, np.arange(10000, dtype=np.float32).reshape(100, 100), wcs.to_header())
            with patch.object(astro_katalog, "astap_loesen", side_effect=AssertionError("WCS bereits vorhanden")):
                ergebnis = astro_katalog.katalog_vorschlaege(datei)
            self.assertIn("M42 - Orionnebel (NGC 1976)", ergebnis.namen)
            self.assertNotIn("M31 - Andromedagalaxie (NGC 224)", ergebnis.namen)
            self.assertEqual(astro_katalog.fits_vorschau(datei).size, (100, 100))

    def test_astap_timeout_fuehrt_zu_manueller_auswahl(self):
        with tempfile.TemporaryDirectory() as tmp:
            verzeichnis = Path(tmp)
            with patch.object(astro_katalog.subprocess, "run", side_effect=astro_katalog.subprocess.TimeoutExpired("astap", 1)):
                loesung, meldung = astro_katalog.astap_loesen(verzeichnis / "test.fits", verzeichnis, timeout=1)
            self.assertIsNone(loesung)
            self.assertIn("nicht bestimmt", meldung)

    def test_astap_erfolgreiche_loesung_wird_ausgelesen(self):
        with tempfile.TemporaryDirectory() as tmp:
            verzeichnis = Path(tmp)
            (verzeichnis / "loesung.ini").write_text(
                "PLTSOLVD=T\nCRVAL1=83.822\nCRVAL2=-5.391\n"
                "CRPIX1=50\nCRPIX2=50\nCD1_1=-0.01\nCD1_2=0\nCD2_1=0\nCD2_2=0.01\n"
            )
            with patch.object(astro_katalog.subprocess, "run", return_value=MagicMock(returncode=0)):
                loesung, meldung = astro_katalog.astap_loesen(verzeichnis / "test.fits", verzeichnis)
            self.assertIsNotNone(loesung)
            self.assertEqual(meldung, "")
            self.assertAlmostEqual(loesung.wcs.crval[0], 83.822)

    def test_ra_ueberlauf_wird_beruecksichtigt(self):
        from astropy.coordinates import SkyCoord
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [359.9, 0]
        wcs.wcs.crpix = [50.5, 50.5]
        wcs.wcs.cdelt = [-0.01, 0.01]
        zeilen = [
            {"Name": "NGC0001", "M": "", "Common names": ""},
            {"Name": "NGC0002", "M": "", "Common names": ""},
        ]
        koordinaten = SkyCoord([0.1, 180], [0, 0], unit="deg")
        with patch.object(astro_katalog, "katalog_laden", return_value=(zeilen, koordinaten)):
            namen, anzahl = astro_katalog.objekte_im_bild(wcs, 100, 100)
        self.assertEqual((namen, anzahl), (["NGC 1"], 1))


if __name__ == "__main__":
    unittest.main()
