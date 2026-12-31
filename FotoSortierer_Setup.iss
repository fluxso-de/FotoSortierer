[Setup]
AppId={{EE78BC33-7B65-4AD9-8EA3-D07F960ABA54}
AppName=FotoSortierer
AppVersion=1.3.0
AppPublisher=FotoSortierer
DefaultDirName={localappdata}\Programs\FotoSortierer
DefaultGroupName=FotoSortierer
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=FotoSortierer_Setup
UninstallDisplayIcon={app}\FotoSortierer_OpenNGC.exe
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern

[Languages]
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "Desktopverknüpfung erstellen"; GroupDescription: "Zusätzliche Verknüpfungen:"

[Files]
#include "build\Update_GitHub\install-dateien.iss"

[Icons]
Name: "{autoprograms}\FotoSortierer"; Filename: "{app}\FotoSortierer_OpenNGC.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\FotoSortierer"; Filename: "{app}\FotoSortierer_OpenNGC.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\FotoSortierer_OpenNGC.exe"; Description: "FotoSortierer starten"; Flags: nowait postinstall skipifsilent

[Code]
function DateiAenderung(const Dateiname, Pruefsumme: String): Boolean;
begin
  if not FileExists(Dateiname) then
    Result := True
  else
    Result := CompareText(GetSHA256OfFile(Dateiname), Pruefsumme) <> 0;
end;
