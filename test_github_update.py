import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request
import uuid

import github_update as update
import installer_manifest


class Antwort(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class GitHubUpdateTest(unittest.TestCase):
    def release(self, tag="v1.4.0", url=None, digest=None, groesse=4):
        return {
            "tag_name": tag,
            "assets": [{
                "name": "Setup.exe",
                "browser_download_url": url or f"https://github.com/{update.REPOSITORY}/releases/download/{tag}/Setup.exe",
                "digest": digest or "sha256:" + hashlib.sha256(b"test").hexdigest(),
                "size": groesse,
            }],
        }

    def pruefen(self, release):
        with patch.object(update, "urlopen", return_value=Antwort(json.dumps(release).encode())):
            return update.update_pruefen("1.3.0")

    def test_neues_release_mit_geprueftem_asset(self):
        ergebnis = self.pruefen(self.release())
        self.assertEqual(ergebnis.version, "1.4.0")
        self.assertEqual(ergebnis.sha256, hashlib.sha256(b"test").hexdigest())
        self.assertEqual(ergebnis.groesse, 4)

    def test_keine_neuere_version(self):
        self.assertIsNone(self.pruefen(self.release(tag="v1.3.0")))

    def test_fehlendes_release_wird_ausdruecklich_gemeldet(self):
        fehler = HTTPError(update.RELEASE_API, 404, "not found", {}, None)
        with patch.object(update, "urlopen", side_effect=fehler), self.assertRaisesRegex(update.UpdateFehler, "Kein veröffentlichtes Release"):
            update.update_pruefen("1.3.0")

    def test_fremde_url_oder_fehlende_pruefsumme_wird_abgelehnt(self):
        for release in (
            self.release(url="https://example.com/Setup.exe"),
            self.release(digest="unbekannt"),
            self.release(groesse=update.MAX_SETUP_BYTES + 1),
        ):
            with self.subTest(release=release), self.assertRaises(update.UpdateFehler):
                self.pruefen(release)

    def test_download_wird_geprueft_und_bei_fehler_entfernt(self):
        info = update.UpdateInfo("1.4.0", "https://github.com/test", hashlib.sha256(b"test").hexdigest(), 4)
        with tempfile.TemporaryDirectory() as tmp:
            opener = MagicMock()
            opener.open.return_value = Antwort(b"test")
            with patch.object(update, "build_opener", return_value=opener), \
                 patch.object(update.tempfile, "tempdir", tmp):
                pfad = update.setup_herunterladen(info, lambda *args: None)
            self.assertEqual(pfad.read_bytes(), b"test")
            pfad.unlink()
            opener.open.return_value = Antwort(b"oops")
            with patch.object(update, "build_opener", return_value=opener), \
                 patch.object(update.tempfile, "tempdir", tmp), \
                 self.assertRaises(update.UpdateFehler):
                update.setup_herunterladen(info, lambda *args: None)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_weiterleitung_auf_fremde_oder_unsichere_domain_wird_abgelehnt(self):
        handler = update.SichereWeiterleitung()
        req = Request("https://github.com/test")
        for url in ("http://github.com/test", "https://example.com/Setup.exe"):
            with self.subTest(url=url), self.assertRaises(update.UpdateFehler):
                handler.redirect_request(req, None, 302, "", {}, url)


class InstallerManifestTest(unittest.TestCase):
    def test_manifest_vergleicht_den_inhalt_jeder_datei(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ordner").mkdir()
            (root / "ordner" / "eins.bin").write_bytes(b"eins")
            (root / "zwei.bin").write_bytes(b"zwei")
            zeilen = list(installer_manifest.installer_zeilen(root))
        self.assertEqual(len(zeilen), 2)
        self.assertTrue(any(hashlib.sha256(b"eins").hexdigest() in zeile and r"{app}\ordner\eins.bin" in zeile for zeile in zeilen))
        self.assertTrue(any(hashlib.sha256(b"zwei").hexdigest() in zeile and r"{app}\zwei.bin" in zeile for zeile in zeilen))

    def test_installer_ergaenzt_fehlende_und_ersetzt_nur_geaenderte_dateien(self):
        compiler_name = os.environ.get("ISCC") or shutil.which("ISCC.exe")
        if not compiler_name or not Path(compiler_name).is_file():
            self.skipTest("Inno-Setup-Compiler nicht vorhanden")
        compiler = Path(compiler_name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            quelle = root / "quelle"
            quelle.mkdir()
            for name in ("gleich.dat", "geaendert.dat", "fehlend.dat", "sonder'{.dat"):
                (quelle / name).write_bytes(name.encode())
            ziel = root / "ziel"
            app_id = str(uuid.uuid4()).upper()
            setup_code = (Path(__file__).parent / "FotoSortierer_Setup.iss").read_text(encoding="utf-8").split("[Code]\n", 1)[1]
            script = root / "test.iss"
            script.write_text(
                "[Setup]\n"
                f"AppId={{{{{app_id}}}\n"
                "AppName=FotoSortierer-Installertest\nAppVersion=1.0.0\n"
                "PrivilegesRequired=lowest\n"
                f"DefaultDirName={ziel}\nOutputDir={root}\nOutputBaseFilename=test-setup\n"
                "Compression=none\n"
                "[Files]\n" + "\n".join(installer_manifest.installer_zeilen(quelle)) +
                "\n[Code]\n" + setup_code,
                encoding="utf-8",
            )
            subprocess.run([str(compiler), "--quiet", str(script)], check=True, capture_output=True, timeout=120)
            installer = root / "test-setup.exe"
            argumente = [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/NOICONS", f"/DIR={ziel}"]
            uninstaller = ziel / "unins000.exe"
            try:
                subprocess.run(argumente, check=True, capture_output=True, timeout=120)
                gleich = ziel / "gleich.dat"
                os.utime(gleich, (946684800, 946684800))
                vorher = gleich.stat().st_mtime_ns
                (ziel / "geaendert.dat").write_bytes(b"manuell geaendert")
                (ziel / "fehlend.dat").unlink()
                subprocess.run(argumente, check=True, capture_output=True, timeout=120)
                self.assertEqual(gleich.stat().st_mtime_ns, vorher)
                self.assertEqual((ziel / "geaendert.dat").read_bytes(), b"geaendert.dat")
                self.assertEqual((ziel / "fehlend.dat").read_bytes(), b"fehlend.dat")
                self.assertEqual((ziel / "sonder'{.dat").read_bytes(), b"sonder'{.dat")
            finally:
                if uninstaller.is_file():
                    subprocess.run(
                        [str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"],
                        check=True, capture_output=True, timeout=120,
                    )
            frist = time.monotonic() + 10
            while ziel.exists() and time.monotonic() < frist:
                time.sleep(0.1)
            self.assertFalse(ziel.exists(), list(ziel.rglob("*")) if ziel.exists() else [])


if __name__ == "__main__":
    unittest.main()
