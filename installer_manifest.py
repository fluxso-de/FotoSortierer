import argparse
import hashlib
from pathlib import Path


def installer_zeilen(programmordner):
    root = Path(programmordner).resolve(strict=True)
    dateien = sorted(root.rglob("*"))
    for datei in dateien:
        if datei.is_symlink():
            raise ValueError(f"Symbolischer Link im Programmordner: {datei}")
        if not datei.is_file():
            continue
        relativ = datei.relative_to(root)
        with datei.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        ziel = str(relativ).replace("{", "{{")
        ziel_pfad = ("{app}\\" + ziel).replace("'", "''")
        ziel_ordner = str(relativ.parent).replace("{", "{{")
        ziel_ordner = "{app}" if ziel_ordner == "." else "{app}\\" + ziel_ordner
        yield (
            f'Source: "{datei}"; DestDir: "{ziel_ordner}"; Flags: ignoreversion; '
            f"Check: DateiAenderung(ExpandConstant('{ziel_pfad}'), '{digest}')"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("programmordner", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    zeilen = list(installer_zeilen(args.programmordner))
    if not zeilen:
        raise ValueError("Der Programmordner enthält keine Dateien.")
    args.manifest.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    print(f"{len(zeilen)} Dateien für die Update-Installation vorbereitet.")


if __name__ == "__main__":
    main()
